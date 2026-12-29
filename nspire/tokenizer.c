#include "roai.h"
#include <stdlib.h>
#include <string.h>
static uint32_t hashbyte(uint32_t h,unsigned char b){return (h^b)*16777619u;}
static int read_hash(FILE*f,void*p,size_t n,uint32_t*h){
    if(fread(p,1,n,f)!=n)return 0;
    unsigned char*b=p;for(size_t i=0;i<n;i++)*h=hashbyte(*h,b[i]);return 1;
}
static uint32_t key(uint32_t a,uint32_t b){return (a*0x9e3779b1u)^(b*0x85ebca6bu);}
static uint32_t lookup(const Tokenizer*t,uint32_t a,uint32_t b){
    uint32_t i=key(a,b)&(t->cap-1);
    while(t->table[i].id){
        if(t->table[i].a==a&&t->table[i].b==b)return t->table[i].id;
        i=(i+1)&(t->cap-1);
    }
    return 0;
}
static int u32(FILE*f,uint32_t*v,uint32_t*h){
    unsigned char b[4];if(!read_hash(f,b,4,h))return 0;
    *v=(uint32_t)b[0]|(uint32_t)b[1]<<8|(uint32_t)b[2]<<16|(uint32_t)b[3]<<24;return 1;
}
void tok_free(Tokenizer*t){
    if(t->pieces){for(uint32_t i=0;i<t->vocab;i++)free(t->pieces[i].text);}
    free(t->pieces);free(t->table);memset(t,0,sizeof *t);
}
int tok_load(Tokenizer*t,const char*name){
    memset(t,0,sizeof *t);FILE*f=fopen(name,"rb");if(!f)return 0;
    uint32_t h=2166136261u,n=0;char magic[4];
    if(!read_hash(f,magic,4,&h)||memcmp(magic,"RTK1",4)||!u32(f,&t->vocab,&h)||
       !u32(f,&n,&h)||t->vocab<261||t->vocab>65535||n!=t->vocab-261)goto fail;
    t->pieces=calloc(t->vocab,sizeof(Piece));t->cap=1;
    while(t->cap<2*n+2)t->cap*=2;
    t->table=calloc(t->cap,sizeof(Merge));
    if(!t->pieces||!t->table)goto fail;
    t->memory=sizeof(Piece)*t->vocab+sizeof(Merge)*t->cap;
    for(uint32_t i=0;i<t->vocab;i++){
        Piece*p=&t->pieces[i];if(!u32(f,&p->len,&h)||p->len>8192||
            t->memory+p->len>8*1024*1024)goto fail;
        if(i<BYTE0&&p->len)goto fail;
        if(i>=BYTE0&&i<261&&p->len!=1)goto fail;
        if(p->len){
            p->text=malloc(p->len);if(!p->text||!read_hash(f,p->text,p->len,&h))goto fail;
            t->memory+=p->len;
            if(i<261&&p->text[0]!=(unsigned char)(i-BYTE0))goto fail;
        }
    }
    for(uint32_t i=261;i<t->vocab;i++){
        uint32_t a,b;if(!u32(f,&a,&h)||!u32(f,&b,&h)||a<BYTE0||b<BYTE0||a>=i||b>=i||lookup(t,a,b))goto fail;
        Piece*p=t->pieces+i,*pa=t->pieces+a,*pb=t->pieces+b;
        if(p->len!=pa->len+pb->len||memcmp(p->text,pa->text,pa->len)||memcmp(p->text+pa->len,pb->text,pb->len))goto fail;
        uint32_t j=key(a,b)&(t->cap-1);while(t->table[j].id)j=(j+1)&(t->cap-1);
        t->table[j]=(Merge){a,b,i};
    }
    if(fgetc(f)!=EOF)goto fail;
    fclose(f);t->hash=h;return 1;
fail:fclose(f);tok_free(t);return 0;
}
static int spacebyte(unsigned char b){return b==32||(b>=9&&b<=13);}
int tok_encode(const Tokenizer*t,const char*text,uint32_t*out,size_t cap){
    const unsigned char*p=(const unsigned char*)text;size_t n=0;
    while(*p){
        size_t len=1;
        if(!spacebyte(*p))while(p[len]&&!spacebyte(p[len]))len++;
        if(len>8192)return -1;
        uint32_t *s=malloc(len*sizeof(uint32_t));if(!s)return -1;
        for(size_t i=0;i<len;i++)s[i]=p[i]+BYTE0;
        p+=len;
        while(len>1){
            uint32_t best=0;size_t at=0;
            for(size_t i=0;i+1<len;i++){
                uint32_t id=lookup(t,s[i],s[i+1]);
                if(id&&(!best||id<best)){best=id;at=i;}
            }
            if(!best)break;
            s[at]=best;memmove(s+at+1,s+at+2,(len-at-2)*sizeof *s);len--;
        }
        if(n+len>cap){free(s);return -1;}
        memcpy(out+n,s,len*sizeof *s);n+=len;free(s);
    }
    return (int)n;
}
