#include "roai.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#ifdef RO_NSPIRE
#include <libndls.h>
#else
#include <signal.h>
static volatile sig_atomic_t interrupted=0;
static void sigint_handler(int sig){(void)sig;interrupted=1;}
#endif

static int cancel(void*unused){
    (void)unused;
#ifdef RO_NSPIRE
    return isKeyPressed(KEY_NSPIRE_ESC);
#else
    return interrupted;
#endif
}
static void reset_cancel(void){
#ifndef RO_NSPIRE
    interrupted=0;
#endif
}
static double elapsed(time_t start){
    time_t now=time(NULL);return now==(time_t)-1||start==(time_t)-1?0:difftime(now,start);
}
static void path_join(char*out,size_t cap,const char*base,const char*file){
    snprintf(out,cap,"%s%s",base,file);
}
static void base_dir(char*out,size_t cap,const char*exe){
    const char*p=strrchr(exe,'/');
#ifdef _WIN32
    const char*w=strrchr(exe,'\\');if(w&&(!p||w>p))p=w;
#endif
    size_t n=p?(size_t)(p-exe+1):0;
    if(n>=cap)n=cap-1;
    memcpy(out,exe,n);out[n]=0;
}
static void wr32(FILE*f,uint32_t n){unsigned char a[4]={(unsigned char)n,(unsigned char)(n>>8),(unsigned char)(n>>16),(unsigned char)(n>>24)};fwrite(a,1,4,f);}
static int rd32(FILE*f,uint32_t*x){unsigned char a[4];if(fread(a,1,4,f)!=4)return 0;*x=(uint32_t)a[0]|(uint32_t)a[1]<<8|(uint32_t)a[2]<<16|(uint32_t)a[3]<<24;return 1;}
static int save_history(const char*path,const Tokenizer*t,const uint32_t*h,int n){
    char tmp[1024];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return 0;
    FILE*f=fopen(tmp,"wb");if(!f)return 0;
    fwrite("RH01",1,4,f);wr32(f,t->hash);wr32(f,(uint32_t)n);
    for(int i=0;i<n;i++)wr32(f,h[i]);
    int ok=!ferror(f);if(fclose(f))ok=0;
    if(!ok){remove(tmp);return 0;}
    if(rename(tmp,path)){
#ifdef RO_NSPIRE
        // Some calculator filesystems cannot replace existing destinations.
        // Preserve old session if replacement is unavailable.
        char bak[1024];if(snprintf(bak,sizeof bak,"%s.bak",path)>=(int)sizeof bak)return 0;
        remove(bak);
        if(rename(path,bak))return 0;
        if(rename(tmp,path)){rename(bak,path);return 0;}
        remove(bak);
#else
        // Windows CRT rename may not replace existing files.
        #ifdef _WIN32
        char bak[1024];if(snprintf(bak,sizeof bak,"%s.bak",path)>=(int)sizeof bak)return 0;
        remove(bak);if(rename(path,bak))return 0;
        if(rename(tmp,path)){rename(bak,path);return 0;}remove(bak);
        #else
        return 0;
        #endif
#endif
    }return 1;
}
static int load_history(const char*path,const Tokenizer*t,uint32_t*h,int cap){
    FILE*f=fopen(path,"rb");if(!f)return 0;
    char magic[4];uint32_t hash,n;int ok=fread(magic,1,4,f)==4&&!memcmp(magic,"RH01",4)&&rd32(f,&hash)&&hash==t->hash&&rd32(f,&n)&&n>=1&&n<=(uint32_t)cap;
    if(ok)for(uint32_t i=0;i<n;i++)if(!rd32(f,h+i)||h[i]>=t->vocab){ok=0;break;}
    if(ok&&(h[0]!=BOS||fgetc(f)!=EOF))ok=0;
    fclose(f);return ok?(int)n:0;
}
#ifdef RO_NSPIRE
// NspireIO may not support Unicode glyphs. Preserve UTF-8 token IDs in history
// but transliterate common Turkish characters for the small native console.
static uint32_t utf_cp;
static unsigned utf_left;
static void display_reset(void){if(utf_left)putchar('?');utf_cp=0;utf_left=0;}
static void display_byte(unsigned char c){
    if(utf_left){
        if((c&0xc0)!=0x80){display_reset();display_byte(c);return;}
        utf_cp=(utf_cp<<6)|(c&0x3f);
        if(--utf_left)return;
        switch(utf_cp){
        case 0x00e7: putchar('c');break;case 0x00c7: putchar('C');break;
        case 0x011f: putchar('g');break;case 0x011e: putchar('G');break;
        case 0x0131: putchar('i');break;case 0x0130: putchar('I');break;
        case 0x00f6: putchar('o');break;case 0x00d6: putchar('O');break;
        case 0x015f: putchar('s');break;case 0x015e: putchar('S');break;
        case 0x00fc: putchar('u');break;case 0x00dc: putchar('U');break;
        case 0x00d7: putchar('*');break;case 0x2212: putchar('-');break;
        default:putchar('?');break;
        }return;
    }
    if(c<128){if(c>=32||c=='\n'||c=='\t')putchar(c);}
    else if((c&0xe0)==0xc0){utf_cp=c&31;utf_left=1;}
    else if((c&0xf0)==0xe0){utf_cp=c&15;utf_left=2;}
    else if((c&0xf8)==0xf0){utf_cp=c&7;utf_left=3;}
    else putchar('?');
}
#else
static void display_reset(void){}
static void display_byte(unsigned char c){if(c>=32||c=='\n'||c=='\t')putchar(c);}
#endif
static void piece(const Tokenizer*t,uint32_t id){
    if(id>=t->vocab)return;
    const Piece*p=t->pieces+id;
    for(uint32_t i=0;i<p->len;i++)display_byte(p->text[i]);
    fflush(stdout);
}
static void show_history(const Tokenizer*t,const uint32_t*h,int n){
    for(int i=0;i<n;i++){
        switch(h[i]){
        case USER:display_reset();printf("\nYou: ");break;case ASSISTANT:display_reset();printf("\nRoAI: ");break;
        case EOS:display_reset();puts("");break;case PAD:case BOS:break;default:piece(t,h[i]);break;
        }
    }puts("");
}
static int trim(uint32_t*h,int*n,int need,int ctx){
    // Remove complete oldest turns until there is space. Never split current input.
    int trimmed=0;
    while(*n+need>ctx&&*n>1){
        int i=2;while(i<*n&&h[i]!=USER)i++;
        memmove(h+1,h+i,(size_t)(*n-i)*sizeof *h);*n-=i-1;trimmed=1;
    }
    return trimmed;
}
static int input_line(char*s,size_t cap){
    if(!fgets(s,(int)cap,stdin))return 0;
    size_t n=strlen(s);
    if(n&&s[n-1]!='\n'&&!feof(stdin)){int c;while((c=getchar())!=EOF&&c!='\n'){} puts("Input too long.");s[0]=0;return 1;}
    while(n&&(s[n-1]=='\n'||s[n-1]=='\r'))s[--n]=0;
    return 1;
}
typedef struct {int enabled,decoding,token;time_t start;} ProgressState;
static void show_progress(void*opaque,const char*phase,unsigned n,unsigned total){
    ProgressState*p=opaque;
    if(!p->enabled)return;
    if(!strcmp(phase,"Layer")){
        if(p->decoding&&n!=1&&n!=total&&n%4!=0)return;
        if(p->decoding&&n==1)printf("\n[Generating token %d]\n",p->token);
        unsigned done=(n-1)*10/total;
        printf("%s %02u/%02u [",p->decoding?"Decode":"Prefill",n,total);
        for(unsigned i=0;i<10;i++)putchar(i<done?'#':'.');
        printf("] %.0fs\n",elapsed(p->start));
    }else printf("Vocabulary %u%% | %.0fs\n",n,elapsed(p->start));
    fflush(stdout);
}
static void help(void){
    puts("/help  /history  /clear  /quit");
    puts("/limit N  /temp N  /stats");
    puts("/cache 0..12 (MiB) /mode fast|precise");
    puts("/progress 0|1 (layer display)");
    puts(":calc expression (numeric)");
    puts(":cas expression (manual TI CAS)");
    puts(":cas-result expression = result");
    puts(":roio status (disabled interface)");
}
#ifndef RO_NSPIRE
static int debug_logits(Model*m,int argc,char**argv,int start,int fast,int batch){
    if(argc<=start||argc-start>(int)m->c.context)return 1;
    uint32_t ids[RO_MAXCTX];
    m->fast=fast;
    int len=argc-start;
    for(int i=0;i<len;i++){
        char*e;unsigned long v=strtoul(argv[i+start],&e,10);
        if(*e||v>=m->c.vocab)return 1;
        ids[i]=(uint32_t)v;
    }
    for(int i=0;i<len;){
        int n=len-i;if(n>batch)n=batch;
        if(!model_prefill(m,ids+i,i,n,i+n==len))return 1;
        i+=n;
    }
    for(uint32_t i=0;i<m->c.vocab;i++)printf("%.9g\n",(double)m->logits[i]);
    fprintf(stderr,"disk_bytes=%llu cache_bytes=%llu\n",(unsigned long long)m->disk_bytes,(unsigned long long)m->cache_bytes);
    return 0;
}
#endif
int main(int argc,char**argv){
#ifndef RO_NSPIRE
    signal(SIGINT,sigint_handler);
#endif
    char base[768],mp[1024],tp[1024],hp[1024];
    base_dir(base,sizeof base,argc>0?argv[0]:"");
    path_join(mp,sizeof mp,base,"roai_model.tns");path_join(tp,sizeof tp,base,"roai_tokenizer.tns");
    path_join(hp,sizeof hp,base,"roai_history.tns");
    #ifndef RO_NSPIRE
    int arg=1;
    if(argc>2&&strcmp(argv[1],"--dir")==0){
        snprintf(base,sizeof base,"%s/",argv[2]);arg=3;
        path_join(mp,sizeof mp,base,"roai_model.tns");path_join(tp,sizeof tp,base,"roai_tokenizer.tns");
        path_join(hp,sizeof hp,base,"roai_history.tns");
    }
#endif
    Tokenizer tok;Model m;
    int loaded=tok_load(&tok,tp);
#ifdef RO_NSPIRE
    if(!loaded){
        // Fallback for launchers that pass only the executable filename.
        strcpy(base,"/documents/RoAI/");
        path_join(mp,sizeof mp,base,"roai_model.tns");path_join(tp,sizeof tp,base,"roai_tokenizer.tns");
        path_join(hp,sizeof hp,base,"roai_history.tns");loaded=tok_load(&tok,tp);
    }
#endif
    if(!loaded){printf("Tokenizer missing or corrupt:\n%s\n",tp);return 1;}
    #ifndef RO_NSPIRE
    if(arg<argc&&!strcmp(argv[arg],"--encode")&&arg+1<argc){
        uint32_t ids[8192];int n=tok_encode(&tok,argv[arg+1],ids,8192);
        if(n<0){tok_free(&tok);return 1;}
        for(int i=0;i<n;i++)printf("%u%s",ids[i],i+1==n?"\n":" ");
        tok_free(&tok);return 0;
    }
    #endif
    if(!model_load(&m,mp)){printf("Model missing/corrupt or RAM too low:\n%s\n",mp);tok_free(&tok);return 1;}
    if(m.c.hash!=tok.hash||m.c.vocab!=tok.vocab){puts("Model and tokenizer do not match.");model_free(&m);tok_free(&tok);return 1;}
    m.cancel=cancel;
    #ifndef RO_NSPIRE
    if(arg<argc&&(!strcmp(argv[arg],"--logits")||!strcmp(argv[arg],"--fast-logits")||
                 !strcmp(argv[arg],"--fast-seq-logits")||!strcmp(argv[arg],"--precise-batch-logits")||
                 !strcmp(argv[arg],"--fast-cache-logits"))){
        int fast=strncmp(argv[arg],"--fast",6)==0;
        int batch=!strcmp(argv[arg],"--logits")||!strcmp(argv[arg],"--fast-seq-logits")?1:RO_PREFILL_BATCH;
        if(!strcmp(argv[arg],"--fast-cache-logits"))model_cache_set(&m,4);
        int rc=debug_logits(&m,argc,argv,arg+1,fast,batch);model_free(&m);tok_free(&tok);return rc;
    }
    #endif
    int ctx=(int)m.c.context,limit=ctx>64?8:12,cached=0;
    uint32_t h[RO_MAXCTX],user[RO_MAXCTX];int n=load_history(hp,&tok,h,ctx);
    if(!n){h[0]=BOS;n=1;}
    float temp=.75f;uint32_t rng=(uint32_t)time(NULL)^0x12345678u;if(!rng)rng=1;
    char line[2048];
    puts("RoAI Extreme FAST v2");
    ProgressState progress={1,0,0,0};
    m.progress=show_progress;m.progress_ctx=&progress;
    // Lazy weight cache: if memory allocation fails, run streamed without it.
    if(!model_cache_set(&m,4))puts("Weight cache unavailable; streaming only.");
    printf("%u vocab, %u layers, %u context\n",m.c.vocab,m.c.layers,m.c.context);
    printf("Tracked heap %.2f MiB; history %d tokens\n",(m.memory+tok.memory)/1048576.0,n);
    puts("ESC stops. /help for commands. /limit 1 for test.");
    while(1){
        printf("\nYou> ");fflush(stdout);reset_cancel();
        if(!input_line(line,sizeof line))break;
        if(!*line)continue;
        if(line[0]=='/')line[0]=':';
        if(!strcmp(line,":quit"))break;
        if(!strcmp(line,":help")){help();continue;}
        if(!strcmp(line,":history")){show_history(&tok,h,n);continue;}
        if(!strcmp(line,":clear")){h[0]=BOS;n=1;cached=0;if(!save_history(hp,&tok,h,n))puts("Save failed.");else puts("History cleared.");continue;}
        if(!strcmp(line,":stats")){
            printf("Heap %.2f MiB | context %d/%d | KV %d\n",(m.memory+tok.memory)/1048576.0,n,ctx,cached);
            printf("Weight cache %.2f MiB | %s\n",m.cache_size/1048576.0,m.fast?"fast INT8":"precise FP32");
            printf("Read %.2f MiB | cache hits %.2f MiB\n",(double)m.disk_bytes/1048576.0,(double)m.cache_bytes/1048576.0);continue;
        }
        if(!strncmp(line,":cache ",7)){
            char*e;long v=strtol(line+7,&e,10);
            if(e==line+7||*e||v<0||v>12)puts("Cache range 0..12 MiB.");
            else if(!model_cache_set(&m,(unsigned)v))puts("Not enough RAM. Cache disabled.");
            else printf("Weight cache %.2f MiB (lazy fill)\n",m.cache_size/1048576.0);
            continue;
        }
        if(!strncmp(line,":mode ",6)){
            if(!strcmp(line+6,"fast")){m.fast=1;cached=0;puts("Fast INT8 activations; KV will rebuild.");}
            else if(!strcmp(line+6,"precise")){m.fast=0;cached=0;puts("Precise FP32 activations; KV will rebuild.");}
            else puts("Use /mode fast or /mode precise.");
            continue;
        }
        if(!strncmp(line,":progress ",10)){
            if(!strcmp(line+10,"0"))progress.enabled=0;
            else if(!strcmp(line+10,"1"))progress.enabled=1;
            else puts("Use /progress 0 or /progress 1.");
            continue;
        }
        if(!strncmp(line,":limit ",7)){
            char*e;long v=strtol(line+7,&e,10);if(*e||v<1||v>=ctx-4)puts("Invalid limit.");else {limit=(int)v;printf("Limit %d tokens\n",limit);}continue;
        }
        if(!strncmp(line,":temp ",6)){
            char*e;double v=strtod(line+6,&e);if(e==line+6||*e||!isfinite(v)||v<0||v>2)puts("Temperature 0..2.");else temp=(float)v;continue;
        }
        if(!strncmp(line,":calc ",6)){
            double v;if(ro_calc(line+6,&v))printf("Numeric result: %.12g\n",v);else puts("Invalid numeric expression (radians).");continue;
        }
        if(!strncmp(line,":cas ",5)){
            printf("Open TI Calculator or RoAI CAS Lua helper.\nEvaluate: %s\nThen enter :cas-result expression = result\n",line+5);continue;
        }
        if(!strncmp(line,":roio ",6)){
            char reply[128];roio_command(line+6,reply,sizeof reply);puts(reply);continue;
        }
        int iscas=!strncmp(line,":cas-result ",12);
        if(line[0]==':'&&!iscas){puts("Unknown command. :help");continue;}
        if(iscas){
            const char*res=line+12;if(!*res){puts("Provide expression = result.");continue;}
            int a=tok_encode(&tok,"User supplied TI CAS result:",user,RO_MAXCTX);
            int b=a<0?-1:tok_encode(&tok,res,user+a,RO_MAXCTX-(size_t)a);
            if(a<0||b<0||a+b+4>ctx){puts("Result too long.");continue;}
            if(trim(h,&n,a+b+3,ctx))cached=0;
            h[n++]=USER;memcpy(h+n,user,a*sizeof *user);n+=a;
            h[n++]=ASSISTANT;memcpy(h+n,user+a,b*sizeof *user);n+=b;h[n++]=EOS;
            if(!save_history(hp,&tok,h,n))puts("Save failed.");
            puts("CAS result added as user-supplied context.");continue;
        }
        int un=tok_encode(&tok,line,user,RO_MAXCTX);
        if(un<0||un+4>=ctx){puts("Prompt too long for this context.");continue;}
        int budget=limit;if(budget>ctx-un-4)budget=ctx-un-4;
        if(trim(h,&n,un+2+budget+1,ctx))cached=0;
        int previous_n=n;
        h[n++]=USER;memcpy(h+n,user,(size_t)un*sizeof *h);n+=un;h[n++]=ASSISTANT;
        printf("Prompt %d tokens (%d cached).\n",n,cached);fflush(stdout);
        int stopped=0;
        time_t st=time(NULL);int generated=0;
        progress.decoding=0;progress.start=st;
        m.error=0;m.interrupted=0;
        // Read each layer just once for up to eight new prompt tokens.
        while(cached<n){
            int count=n-cached;if(count>RO_PREFILL_BATCH)count=RO_PREFILL_BATCH;
            if(progress.enabled){printf("Prefill tokens %d-%d/%d\n",cached+1,cached+count,n);fflush(stdout);}
            if(!model_prefill(&m,h+cached,cached,count,cached+count==n)){stopped=1;break;}
            cached+=count;
        }
        printf("RoAI> ");fflush(stdout);time_t genst=time(NULL);
        while(!stopped&&generated<budget&&n<ctx-1){
            if(cancel(NULL)){m.interrupted=1;stopped=1;break;}
            uint32_t id=model_sample(&m,temp,&rng);
            if(id==EOS)break;
            h[n++]=id;piece(&tok,id);generated++;
            if(generated>=budget||n>=ctx-1)break;
            progress.decoding=1;progress.token=generated+1;progress.start=genst;
            if(!model_forward(&m,id,cached,1)){stopped=1;break;}
            cached++;
#ifdef RO_NSPIRE
            if(generated%8==0){double t=elapsed(genst);printf("\n[%d tokens %.2f t/s]\n",generated,t>0?generated/t:0);fflush(stdout);}
#endif
        }
        display_reset();
        // A canceled prefill must not append a failed conversation turn.
        if(stopped&&!generated){n=previous_n;if(cached>n)cached=n;puts("\nTurn canceled; previous context retained.");}
        else h[n++]=EOS;
        double sec=elapsed(genst);
        printf("\n[%d tokens, %.0fs total, %.2f tok/s%s]\n",generated,elapsed(st),sec>0?generated/sec:0,stopped?(m.interrupted?", interrupted":", inference error"):"");
        if(stopped&&!m.interrupted){puts("Possible model read/numeric error.");cached=0;}
        if(!save_history(hp,&tok,h,n))puts("Warning: history save failed.");
    }
    model_free(&m);tok_free(&tok);return 0;
}
