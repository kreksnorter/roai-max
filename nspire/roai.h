#ifndef ROAI_H
#define ROAI_H
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#define RO_GROUP 64
#define RO_BLOCK 36
#define RO_MAXCTX 512
enum { PAD, BOS, EOS, USER, ASSISTANT, BYTE0 };
typedef struct {
    uint32_t vocab,dim,layers,heads,context,hash;
} Config;
typedef struct {
    uint32_t len;
    unsigned char *text;
} Piece;
typedef struct {uint32_t a,b,id;} Merge;
typedef struct {
    uint32_t vocab,hash,cap;
    Piece *pieces;
    Merge *table;
    size_t memory;
} Tokenizer;
int tok_load(Tokenizer*,const char*);
void tok_free(Tokenizer*);
int tok_encode(const Tokenizer*,const char*,uint32_t*,size_t);
typedef int (*Cancel)(void*);
typedef struct {
    Config c;
    FILE *file;
    long file_size;
    uint32_t chunk_bytes,chunk_count,chunk_open;
    char model_path[1024];
    long emb,pos,*layer,norm;
    int8_t *kc,*vc;
    float *ks,*vs;
    float *x,*z,*q,*k,*v,*a,*u,*tmp,*scores,*logits,*normbuf;
    unsigned char *tile;
    size_t tile_size,memory;
    Cancel cancel;
    void *cancel_ctx;
    int error;
} Model;
int model_load(Model*,const char*);
void model_free(Model*);
int model_forward(Model*,uint32_t token,int pos,int output);
uint32_t model_sample(Model*,float temperature,uint32_t *rng);
int ro_calc(const char*,double*);
int roio_command(const char*,char*,size_t);
#endif
