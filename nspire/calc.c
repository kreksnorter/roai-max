#include "roai.h"
#include <stdlib.h>
#include <math.h>
#include <ctype.h>
#include <string.h>
typedef struct{const char*p;int err,depth;} Parser;
static void ws(Parser*s){while(isspace((unsigned char)*s->p))s->p++;}
static double expr(Parser*);
static double unary(Parser*);
static double atom(Parser*s){
    ws(s);double v=0;
    if(++s->depth>64){s->err=1;s->depth--;return 0;}
    if(*s->p=='('){s->p++;v=expr(s);ws(s);if(*s->p!=')')s->err=1;else s->p++;}
    else if(isalpha((unsigned char)*s->p)){
        char f[16];size_t n=0;while(isalpha((unsigned char)*s->p)){
            if(n+1>=sizeof f){s->err=1;break;}f[n++]=*s->p++;}
        f[n]=0;ws(s);
        if(!strcmp(f,"pi"))v=3.141592653589793;
        else if(!strcmp(f,"e"))v=2.718281828459045;
        else if(*s->p=='('){
            s->p++;double a=expr(s);ws(s);if(*s->p!=')')s->err=1;else s->p++;
            if(!strcmp(f,"sqrt"))v=sqrt(a);else if(!strcmp(f,"sin"))v=sin(a);
            else if(!strcmp(f,"cos"))v=cos(a);else if(!strcmp(f,"tan"))v=tan(a);
            else if(!strcmp(f,"ln"))v=log(a);else if(!strcmp(f,"log"))v=log10(a);
            else if(!strcmp(f,"abs"))v=fabs(a);else if(!strcmp(f,"exp"))v=exp(a);else s->err=1;
        }else s->err=1;
    }else{
        char*end;v=strtod(s->p,&end);if(end==s->p)s->err=1;else s->p=end;
    }
    s->depth--;return v;
}
static double power(Parser*s){
    double v=atom(s);ws(s);
    if(*s->p=='^'){s->p++;v=pow(v,unary(s));}
    return v;
}
static double unary(Parser*s){
    if(++s->depth>64){s->depth--;s->err=1;return 0;}
    ws(s);double v;
    if(*s->p=='-'){s->p++;v=-unary(s);}
    else if(*s->p=='+'){s->p++;v=unary(s);}
    else v=power(s);
    s->depth--;return v;
}
static double term(Parser*s){
    double v=unary(s);ws(s);
    while(!s->err&&(*s->p=='*'||*s->p=='/')){
        char op=*s->p++;double b=unary(s);
        if(op=='*')v*=b;else if(b!=0)v/=b;else s->err=1;ws(s);
    }
    return v;
}
static double expr(Parser*s){
    double v=term(s);ws(s);
    while(!s->err&&(*s->p=='+'||*s->p=='-')){
        char op=*s->p++;double b=term(s);v=op=='+'?v+b:v-b;ws(s);
    }
    return v;
}
int ro_calc(const char*text,double*out){
    Parser s={text,0,0};double v=expr(&s);ws(&s);
    if(s.err||*s.p||!isfinite(v))return 0;
    *out=v;return 1;
}
