#include "roai.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
static size_t rowbytes(uint32_t cols){return (size_t)(cols/RO_GROUP)*RO_BLOCK;}
static long matbytes(uint32_t rows,uint32_t cols){return (long)(rows*rowbytes(cols));}
static uint32_t u32(const unsigned char*b){return (uint32_t)b[0]|(uint32_t)b[1]<<8|(uint32_t)b[2]<<16|(uint32_t)b[3]<<24;}
static int chunk_name(Model*m,uint32_t i,char*out,size_t cap){
    size_t n=strlen(m->model_path);
    if(n<4||strcmp(m->model_path+n-4,".tns"))return 0;
    int k=snprintf(out,cap,"%.*s.%02u.tns",(int)(n-4),m->model_path,i);
    return k>=0&&(size_t)k<cap;
}
static int reader_open(Model*m,const char*path){
    if(strlen(path)>=sizeof m->model_path)return 0;
    strcpy(m->model_path,path);
    m->file=fopen(path,"rb");if(!m->file)return 0;
    unsigned char h[16];if(fread(h,1,4,m->file)!=4)return 0;
    if(!memcmp(h,"RMS1",4)){
        if(fread(h+4,1,12,m->file)!=12||fgetc(m->file)!=EOF)return 0;
        m->file_size=(long)u32(h+4);m->chunk_bytes=u32(h+8);m->chunk_count=u32(h+12);
        if(m->file_size<28||m->file_size>200000000L||m->chunk_bytes<1024||m->chunk_bytes>16777216||
           m->chunk_count<1||m->chunk_count>256||
           m->chunk_count!=((uint32_t)m->file_size+m->chunk_bytes-1)/m->chunk_bytes)return 0;
        fclose(m->file);m->file=NULL;
        for(uint32_t i=0;i<m->chunk_count;i++){
            char name[1100];if(!chunk_name(m,i,name,sizeof name))return 0;
            FILE*f=fopen(name,"rb");if(!f)return 0;
            long expected=m->file_size-(long)i*m->chunk_bytes;
            if(expected>(long)m->chunk_bytes)expected=m->chunk_bytes;
            int okay=!fseek(f,0,SEEK_END)&&ftell(f)==expected;fclose(f);
            if(!okay)return 0;
        }
        m->chunk_open=UINT32_MAX;
    }else{
        if(fseek(m->file,0,SEEK_END))return 0;
        m->file_size=ftell(m->file);if(m->file_size<28)return 0;
    }
    return 1;
}
static int readat(Model*m,long at,void*dst,size_t size){
    if(at<0||at>m->file_size||size>(size_t)(m->file_size-at))goto fail;
    unsigned char*p=dst;
    while(size){
        long offset=at;size_t n=size;
        if(m->chunk_bytes){
            uint32_t i=(uint32_t)at/m->chunk_bytes;offset=(long)((uint32_t)at%m->chunk_bytes);
            size_t avail=m->chunk_bytes-(size_t)offset;if(n>avail)n=avail;
            if(!m->file||m->chunk_open!=i){
                if(m->file)fclose(m->file);
                m->file=NULL;char name[1100];
                if(!chunk_name(m,i,name,sizeof name)||(m->file=fopen(name,"rb"))==NULL)goto fail;
                m->chunk_open=i;
            }
        }
        if(fseek(m->file,offset,SEEK_SET)||fread(p,1,n,m->file)!=n)goto fail;
        p+=n;at+=(long)n;size-=n;
    }
    return 1;
fail:m->error=1;return 0;
}
static float f32(const unsigned char*b){uint32_t x=u32(b);float f;memcpy(&f,&x,4);return f;}
static int nib(unsigned char b){int n=b&15;return n>=8?n-16:n;}
static int canceled(Model*m){return m->cancel&&m->cancel(m->cancel_ctx);}
static int alloc(Model*m,void**p,size_t n,size_t s){
    if(n&&s>SIZE_MAX/n)return 0;
    *p=calloc(n,s);if(!*p)return 0;m->memory+=n*s;return 1;
}
void model_free(Model*m){
    if(m->file)fclose(m->file);
    free(m->layer);free(m->kc);free(m->vc);free(m->ks);free(m->vs);
    free(m->x);free(m->z);free(m->q);free(m->k);free(m->v);free(m->a);free(m->u);free(m->tmp);
    free(m->scores);free(m->logits);free(m->normbuf);free(m->tile);memset(m,0,sizeof *m);
}
int model_load(Model*m,const char*path){
    memset(m,0,sizeof *m);if(!reader_open(m,path))goto fail;
    unsigned char h[28];if(!readat(m,0,h,sizeof h)||memcmp(h,"RME1",4))goto fail;
    m->c=(Config){u32(h+4),u32(h+8),u32(h+12),u32(h+16),u32(h+20),u32(h+24)};
    Config c=m->c;uint32_t d=c.dim;
    if(c.vocab<261||c.vocab>65535||d<64||d>1024||d%64||!c.layers||c.layers>24||
       !c.heads||c.heads>16||d%c.heads||c.context<8||c.context>RO_MAXCTX)goto fail;
    if(!alloc(m,(void**)&m->layer,c.layers,sizeof(long)))goto fail;
    m->emb=28;m->pos=m->emb+matbytes(c.vocab,d);
    long at=m->pos+matbytes(c.context,d);
    for(uint32_t i=0;i<c.layers;i++){
        m->layer[i]=at;at+=2*(long)d*4+4*matbytes(d,d)+matbytes(4*d,d)+matbytes(d,4*d);
    }
    m->norm=at;at+=(long)d*4;
    if(m->file_size!=at)goto fail;
    size_t kv=(size_t)c.layers*c.context*d,s=(size_t)c.layers*c.context*c.heads;
    // Enforce predictable heap ceiling. On hardware, actual free RAM may be lower.
    if(2*kv+2*s*sizeof(float)>24*1024*1024)goto fail;
    #define A(field,n,type) if(!alloc(m,(void**)&m->field,(n),sizeof(type)))goto fail
    A(kc,kv,int8_t);A(vc,kv,int8_t);A(ks,s,float);A(vs,s,float);
    A(x,d,float);A(z,d,float);A(q,d,float);A(k,d,float);A(v,d,float);A(a,d,float);
    A(u,4*d,float);A(tmp,d,float);A(scores,c.context,float);A(logits,c.vocab,float);A(normbuf,d,float);
    m->tile_size=32768;A(tile,m->tile_size,unsigned char);
    #undef A
    return 1;
fail:model_free(m);return 0;
}
static int row(Model*m,long offset,uint32_t n,float*out){
    size_t bytes=rowbytes(n);if(bytes>m->tile_size||!readat(m,offset,m->tile,bytes))return 0;
    const unsigned char*p=m->tile;
    for(uint32_t i=0;i<n;i+=64,p+=36){
        float s=f32(p);if(!isfinite(s)||s<=0)return 0;
        for(int j=0;j<32;j++){out[i+2*j]=s*nib(p[4+j]);out[i+2*j+1]=s*nib(p[4+j]>>4);}
    }
    return 1;
}
static int mm(Model*m,long at,uint32_t rows,uint32_t cols,const float*x,float*y){
    size_t rb=rowbytes(cols);uint32_t chunk=(uint32_t)(m->tile_size/rb);
    if(!chunk)return 0;
    for(uint32_t i=0;i<rows;){
        if(canceled(m))return 0;
        uint32_t n=rows-i<chunk?rows-i:chunk;
        if(!readat(m,at+(long)(i*rb),m->tile,n*rb))return 0;
        for(uint32_t r=0;r<n;r++){
            const unsigned char*p=m->tile+r*rb;float sum=0;
            for(uint32_t k=0;k<cols;k+=64,p+=36){
                float s=f32(p),dot=0;
                if(!isfinite(s)||s<=0)return 0;
                for(uint32_t j=0;j<32;j++){
                    unsigned char v=p[4+j];
                    dot+=(float)nib(v)*x[k+2*j]+(float)nib(v>>4)*x[k+2*j+1];
                }
                sum+=s*dot;
            }
            if(!isfinite(sum))return 0;
            y[i+r]=sum;
        }
        i+=n;
    }
    return 1;
}
static int rms(Model*m,long at,const float*x,float*z){
    uint32_t d=m->c.dim;
    if(!readat(m,at,m->tile,4*d))return 0;
    float sum=0;for(uint32_t i=0;i<d;i++)sum+=x[i]*x[i];
    float inv=1.0f/sqrtf(sum/d+1e-5f);
    for(uint32_t i=0;i<d;i++){z[i]=x[i]*inv*f32(m->tile+4*i);if(!isfinite(z[i]))return 0;}
    return 1;
}
static float cache(int8_t*out,const float*x,uint32_t n){
    float max=0;for(uint32_t i=0;i<n;i++){float a=fabsf(x[i]);if(a>max)max=a;}
    float s=max>0?max/127.0f:1.0f;
    for(uint32_t i=0;i<n;i++){
        float a=x[i]/s;int v=(int)(a+(a>=0?0.5f:-0.5f));if(v>127)v=127;if(v<-127)v=-127;out[i]=(int8_t)v;
    }
    return s;
}
static int attn(Model*m,uint32_t layer,uint32_t pos){
    Config c=m->c;uint32_t hd=c.dim/c.heads;
    size_t base=(size_t)layer*c.context*c.dim, sb=(size_t)layer*c.context*c.heads;
    for(uint32_t h=0;h<c.heads;h++){
        uint32_t start=h*hd;size_t off=base+(size_t)pos*c.dim+start,si=sb+(size_t)pos*c.heads+h;
        m->ks[si]=cache(m->kc+off,m->k+start,hd);m->vs[si]=cache(m->vc+off,m->v+start,hd);
        float mx=-INFINITY;
        for(uint32_t p=0;p<=pos;p++){
            size_t o=base+(size_t)p*c.dim+start;float score=0;
            for(uint32_t j=0;j<hd;j++)score+=m->q[start+j]*m->kc[o+j];
            score*=m->ks[sb+(size_t)p*c.heads+h]/sqrtf((float)hd);
            m->scores[p]=score;if(score>mx)mx=score;
        }
        float s=0;
        for(uint32_t p=0;p<=pos;p++){m->scores[p]=expf(m->scores[p]-mx);s+=m->scores[p];}
        if(!(s>0)||!isfinite(s))return 0;
        memset(m->a+start,0,hd*sizeof(float));
        for(uint32_t p=0;p<=pos;p++){
            size_t o=base+(size_t)p*c.dim+start;
            float w=m->scores[p]/s*m->vs[sb+(size_t)p*c.heads+h];
            for(uint32_t j=0;j<hd;j++)m->a[start+j]+=w*m->vc[o+j];
        }
    }
    return 1;
}
int model_forward(Model*m,uint32_t token,int pos,int output){
    uint32_t d=m->c.dim;
    if(token>=m->c.vocab||pos<0||(uint32_t)pos>=m->c.context||canceled(m))return 0;
    if(!row(m,m->emb+(long)(token*rowbytes(d)),d,m->x)||
       !row(m,m->pos+(long)((uint32_t)pos*rowbytes(d)),d,m->tmp))return 0;
    for(uint32_t i=0;i<d;i++)m->x[i]+=m->tmp[i];
    for(uint32_t l=0;l<m->c.layers;l++){
        long at=m->layer[l];if(!rms(m,at,m->x,m->z))return 0;at+=4*d;
        #define MM(rows,cols,in,out) if(!mm(m,at,(rows),(cols),(in),(out)))return 0;at+=matbytes((rows),(cols))
        MM(d,d,m->z,m->q);MM(d,d,m->z,m->k);MM(d,d,m->z,m->v);
        if(!attn(m,l,(uint32_t)pos))return 0;
        MM(d,d,m->a,m->tmp);for(uint32_t i=0;i<d;i++)m->x[i]+=m->tmp[i];
        if(!rms(m,at,m->x,m->z))return 0;
        at+=4*d;
        MM(4*d,d,m->z,m->u);for(uint32_t i=0;i<4*d;i++)if(m->u[i]<0)m->u[i]=0;
        MM(d,4*d,m->u,m->tmp);for(uint32_t i=0;i<d;i++)m->x[i]+=m->tmp[i];
        #undef MM
    }
    if(output&&(!rms(m,m->norm,m->x,m->z)||!mm(m,m->emb,m->c.vocab,d,m->z,m->logits)))return 0;
    return 1;
}
uint32_t model_sample(Model*m,float temp,uint32_t*rng){
    // Top-32 sampling without allocating a second vocab-sized buffer.
    uint32_t ids[32];float vals[32];int n=0;
    for(uint32_t i=0;i<m->c.vocab;i++){
        if(i==PAD||i==BOS||i==USER||i==ASSISTANT)continue;
        if(!isfinite(m->logits[i]))continue;
        int j=n<32?n:31;if(n==32&&m->logits[i]<=vals[31])continue;
        while(j>0&&m->logits[i]>vals[j-1]){
            if(j<32){vals[j]=vals[j-1];ids[j]=ids[j-1];}j--;
        }
        vals[j]=m->logits[i];ids[j]=i;if(n<32)n++;
    }
    if(!n)return EOS;
    if(temp<=0||n==1)return ids[0];
    float mx=m->logits[ids[0]],s=0;
    for(int i=0;i<n;i++){vals[i]=expf((m->logits[ids[i]]-mx)/temp);s+=vals[i];}
    *rng^=*rng<<13;*rng^=*rng>>17;*rng^=*rng<<5;
    float r=(float)(*rng>>8)*(1.0f/16777216.0f)*s;
    for(int i=0;i<n;i++){r-=vals[i];if(r<=0)return ids[i];}
    return ids[n-1];
}
