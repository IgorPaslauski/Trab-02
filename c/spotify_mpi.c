// spotify_mpi.c (versão otimizada)
// Melhorias de performance:
// 1) Envio MPI em BLOCO ÚNICO por registro (MPI_Probe + MPI_Recv no worker).
// 2) Worker sem busy-wait (retira Iprobe/Barrier).
// 3) Arena allocator para chaves (reduz malloc/free massivo).
// 4) hmap com own_keys=0 quando usando arena.
// 5) Top-K via heap quando --top K é pequeno (evita qsort completo).
//
// Build Windows (MSVC + MS-MPI):
//   cl /O2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I "%MSMPI_INC%" spotify_mpi.c /link /LIBPATH:"%MSMPI_LIB64%" msmpi.lib
// Build Linux:
//   mpicc -O2 -std=c11 -o spotify_mpi spotify_mpi.c
//
// Run:
//   mpiexec -n 8 ./spotify_mpi --csv spotify.csv --top 100

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

// ============================ Utils ============================

static void die(const char *msg)
{
    fprintf(stderr, "FATAL: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
    exit(1);
}

static char *str_ndup(const char *s, size_t n)
{
    char *p = (char *)malloc(n + 1);
    if (!p)
        die("out of memory (str_ndup)");
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static unsigned long hash_str(const char *s)
{
    // djb2
    unsigned long h = 5381;
    int c;
    while ((c = (unsigned char)*s++))
        h = ((h << 5) + h) + c;
    return h;
}

// Normaliza: letras -> minúsculas; dígitos e apóstrofo mantidos; resto vira espaço
static void normalize_inplace(char *s)
{
    for (; *s; ++s)
    {
        unsigned char c = (unsigned char)*s;
        if (isalpha(c))
            *s = (char)tolower(c);
        else if (isdigit(c) || c == '\'')
        { /* keep */
        }
        else
            *s = ' ';
    }
}

// ============================ Arena Allocator ============================

typedef struct ArenaChunk
{
    struct ArenaChunk *next;
    size_t used, cap;
    unsigned char data[1];
} ArenaChunk;

typedef struct
{
    ArenaChunk *head;
    size_t chunk_size;
} Arena;

static Arena *arena_new(size_t chunk_size)
{
    if (chunk_size < (1 << 16))
        chunk_size = (1 << 16); // mínimo 64KB
    Arena *A = (Arena *)calloc(1, sizeof(Arena));
    if (!A)
        die("arena_new oom");
    A->chunk_size = chunk_size;
    return A;
}

static void arena_free(Arena *A)
{
    if (!A)
        return;
    ArenaChunk *c = A->head;
    while (c)
    {
        ArenaChunk *n = c->next;
        free(c);
        c = n;
    }
    free(A);
}

static void *arena_alloc(Arena *A, size_t n)
{
    if (!A->head || A->head->cap - A->head->used < n)
    {
        size_t cap = (n + sizeof(ArenaChunk) + A->chunk_size);
        if (cap < A->chunk_size)
            cap = A->chunk_size;
        ArenaChunk *c = (ArenaChunk *)malloc(sizeof(ArenaChunk) + cap);
        if (!c)
            die("arena_alloc oom");
        c->next = A->head;
        c->used = 0;
        c->cap = cap;
        A->head = c;
    }
    void *p = A->head->data + A->head->used;
    A->head->used += n;
    return p;
}

static char *arena_strdup(Arena *A, const char *s)
{
    size_t n = strlen(s);
    char *p = (char *)arena_alloc(A, n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static char *arena_strndup(Arena *A, const char *s, size_t n)
{
    char *p = (char *)arena_alloc(A, n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

// ============================ HashMap (open addressing) ============================

typedef struct
{
    char *key;
    long long val;
    int used; // 0 empty, 1 used, -1 tombstone
} kv_t;

typedef struct
{
    kv_t *a;
    size_t cap;
    size_t size;
    int own_keys; // 1: free keys on destroy; 0: keys live in arena
} hmap_t;

static hmap_t *hmap_new(size_t cap_hint)
{
    hmap_t *m = (hmap_t *)calloc(1, sizeof(hmap_t));
    if (!m)
        die("hmap_new oom");
    size_t c = 1;
    while (c < cap_hint)
        c <<= 1;
    if (c < 8)
        c = 8;
    m->cap = c;
    m->a = (kv_t *)calloc(m->cap, sizeof(kv_t));
    if (!m->a)
        die("hmap_new table oom");
    m->own_keys = 1;
    return m;
}

static hmap_t *hmap_new_noown(size_t cap_hint)
{ // keys managed outside (arena)
    hmap_t *m = hmap_new(cap_hint);
    m->own_keys = 0;
    return m;
}

static void hmap_free(hmap_t *m)
{
    if (!m)
        return;
    if (m->own_keys)
    {
        for (size_t i = 0; i < m->cap; ++i)
            if (m->a[i].used == 1)
                free(m->a[i].key);
    }
    free(m->a);
    free(m);
}

static kv_t *hmap_find_slot(hmap_t *m, const char *key, int for_insert)
{
    size_t mask = m->cap - 1;
    size_t idx = hash_str(key) & mask;
    kv_t *tomb = NULL;
    for (;;)
    {
        kv_t *e = &m->a[idx];
        if (e->used == 0)
            return for_insert ? (tomb ? tomb : e) : NULL;
        if (e->used == -1)
        {
            if (for_insert && !tomb)
                tomb = e;
        }
        else if (strcmp(e->key, key) == 0)
            return e;
        idx = (idx + 1) & mask;
    }
}

static void hmap_rehash(hmap_t *m)
{
    size_t ncap = m->cap << 1;
    kv_t *old = m->a;
    size_t oldcap = m->cap;
    m->a = (kv_t *)calloc(ncap, sizeof(kv_t));
    if (!m->a)
        die("rehash oom");
    m->cap = ncap;
    m->size = 0;
    for (size_t i = 0; i < oldcap; ++i)
        if (old[i].used == 1)
        {
            kv_t *e = hmap_find_slot(m, old[i].key, 1);
            e->key = old[i].key;
            e->val = old[i].val;
            e->used = 1;
            m->size++;
        }
    free(old);
}

static void hmap_add_owned(hmap_t *m, const char *key, long long delta)
{ // dup key
    if ((m->size + 1) * 10 >= (int)m->cap * 7)
        hmap_rehash(m);
    kv_t *e = hmap_find_slot(m, key, 1);
    if (!e || e->used == 0 || e->used == -1)
    {
        if (!e)
            die("find_slot fail");
        e->key = strdup(key);
        if (!e->key)
            die("oom key");
        e->val = delta;
        e->used = 1;
        m->size++;
    }
    else
    {
        e->val += delta;
    }
}

static void hmap_add_intern(hmap_t *m, Arena *A, const char *key, long long delta)
{ // key in arena
    if ((m->size + 1) * 10 >= (int)m->cap * 7)
        hmap_rehash(m);
    kv_t *e = hmap_find_slot(m, key, 1);
    if (!e || e->used == 0 || e->used == -1)
    {
        if (!e)
            die("find_slot fail");
        e->key = arena_strdup(A, key);
        e->val = delta;
        e->used = 1;
        m->size++;
    }
    else
    {
        e->val += delta;
    }
}

typedef struct
{
    char *key;
    long long val;
} pair_t;

static int pair_cmp_desc(const void *a, const void *b)
{
    const pair_t *x = (const pair_t *)a;
    const pair_t *y = (const pair_t *)b;
    if (y->val != x->val)
        return (y->val > x->val) - (y->val < x->val);
    return strcmp(x->key, y->key);
}

static pair_t *hmap_to_pairs(hmap_t *m, size_t *out_n)
{
    pair_t *arr = (pair_t *)malloc(m->size * sizeof(pair_t));
    if (!arr)
        die("pairs oom");
    size_t k = 0;
    for (size_t i = 0; i < m->cap; ++i)
        if (m->a[i].used == 1)
        {
            arr[k].key = m->a[i].key;
            arr[k].val = m->a[i].val;
            k++;
        }
    *out_n = k;
    return arr;
}

// Top-K via heap min (se K >0 && K << N) — opcional
typedef struct
{
    long long val;
    char *key;
} heap_item;
static void heap_swap(heap_item *a, heap_item *b)
{
    heap_item t = *a;
    *a = *b;
    *b = t;
}
static void heap_up(heap_item *h, int i)
{
    while (i > 0)
    {
        int p = (i - 1) / 2;
        if (h[p].val <= h[i].val)
            break;
        heap_swap(&h[p], &h[i]);
        i = p;
    }
}
static void heap_down(heap_item *h, int n, int i)
{
    for (;;)
    {
        int l = 2 * i + 1, r = l + 1, sm = i;
        if (l < n && h[l].val < h[sm].val)
            sm = l;
        if (r < n && h[r].val < h[sm].val)
            sm = r;
        if (sm == i)
            break;
        heap_swap(&h[i], &h[sm]);
        i = sm;
    }
}

// Serialização: [u32 count] { [u32 slen][bytes][i64 val] }*
static void *hmap_serialize(hmap_t *m, size_t *out_len)
{
    size_t cnt = m->size, total = sizeof(unsigned int);
    for (size_t i = 0; i < m->cap; ++i)
        if (m->a[i].used == 1)
        {
            total += sizeof(unsigned int) + strlen(m->a[i].key) + sizeof(long long);
        }
    unsigned char *buf = (unsigned char *)malloc(total);
    if (!buf)
        die("serialize oom");
    unsigned char *p = buf;
    *(unsigned int *)p = (unsigned int)cnt;
    p += sizeof(unsigned int);
    for (size_t i = 0; i < m->cap; ++i)
        if (m->a[i].used == 1)
        {
            unsigned int sl = (unsigned int)strlen(m->a[i].key);
            memcpy(p, &sl, sizeof(unsigned int));
            p += sizeof(unsigned int);
            memcpy(p, m->a[i].key, sl);
            p += sl;
            memcpy(p, &m->a[i].val, sizeof(long long));
            p += sizeof(long long);
        }
    *out_len = total;
    return buf;
}

static void hmap_merge_serialized(hmap_t *m, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    if (len < sizeof(unsigned int))
        die("bad buffer");
    unsigned int cnt = *(unsigned int *)p;
    p += sizeof(unsigned int);
    for (unsigned int i = 0; i < cnt; ++i)
    {
        if ((size_t)(p - (const unsigned char *)buf) + sizeof(unsigned int) > len)
            die("bad buf");
        unsigned int sl = *(unsigned int *)p;
        p += sizeof(unsigned int);
        if ((size_t)(p - (const unsigned char *)buf) + sl + sizeof(long long) > len)
            die("bad buf");
        char *key = (char *)malloc(sl + 1);
        if (!key)
            die("oom");
        memcpy(key, p, sl);
        key[sl] = '\0';
        p += sl;
        long long val;
        memcpy(&val, p, sizeof(long long));
        p += sizeof(long long);
        hmap_add_owned(m, key, val);
        free(key);
    }
}

// ============================ CSV Parser ============================

typedef struct
{
    char *artist;
    char *song;
    char *link;
    char *text;
} record_t;

static void record_free(record_t *r)
{
    if (!r)
        return;
    free(r->artist);
    free(r->song);
    free(r->link);
    free(r->text);
}

// Lê 4 colunas (artist,song,link,text) aceitando \n dentro de aspas (RFC4180-like)
static int read_csv_record(FILE *f, record_t *out)
{
    int c, in_quotes = 0, started = 0;
    size_t cap = 4096, flen = 0, col = 0;
    char *field = (char *)malloc(cap);
    if (!field)
        die("oom field");
    char *cols[4] = {NULL, NULL, NULL, NULL};

    for (;;)
    {
        c = fgetc(f);
        if (c == EOF)
        {
            if (!started)
            {
                free(field);
                return 0;
            }
            char *v = str_ndup(field, flen);
            if (col < 4)
                cols[col++] = v;
            break;
        }
        started = 1;
        if (in_quotes)
        {
            if (c == '\"')
            {
                int d = fgetc(f);
                if (d == '\"')
                {
                    if (flen + 1 >= cap)
                    {
                        cap <<= 1;
                        field = (char *)realloc(field, cap);
                        if (!field)
                            die("oom");
                    }
                    field[flen++] = '\"';
                }
                else
                {
                    in_quotes = 0;
                    if (d != EOF)
                        ungetc(d, f);
                }
            }
            else
            {
                if (flen + 1 >= cap)
                {
                    cap <<= 1;
                    field = (char *)realloc(field, cap);
                    if (!field)
                        die("oom");
                }
                field[flen++] = (char)c;
            }
        }
        else
        {
            if (c == '\"' && flen == 0)
            {
                in_quotes = 1;
            }
            else if (c == ',')
            {
                char *v = str_ndup(field, flen);
                if (col < 4)
                    cols[col++] = v;
                flen = 0;
            }
            else if (c == '\r')
            {
                // skip
            }
            else if (c == '\n')
            {
                char *v = str_ndup(field, flen);
                if (col < 4)
                    cols[col++] = v;
                break;
            }
            else
            {
                if (flen + 1 >= cap)
                {
                    cap <<= 1;
                    field = (char *)realloc(field, cap);
                    if (!field)
                        die("oom");
                }
                field[flen++] = (char)c;
            }
        }
    }
    for (size_t i = col; i < 4; ++i)
        cols[i] = strdup("");

    free(field);
    out->artist = cols[0];
    out->song = cols[1];
    out->link = cols[2];
    out->text = cols[3];
    return 1;
}

// ============================ Contagens (com arena) ============================

static void count_words(hmap_t *words, Arena *A, const char *text)
{
    if (!text)
        return;
    char *tmp = strdup(text);
    if (!tmp)
        die("oom strdup text");
    normalize_inplace(tmp);
    char *p = tmp;
    while (*p)
    {
        while (*p == ' ')
            p++;
        if (!*p)
            break;
        char *start = p;
        while (*p && *p != ' ')
            p++;
        char ch = *p;
        *p = '\0';
        if (*start)
            hmap_add_intern(words, A, start, 1);
        *p = ch;
    }
    free(tmp);
}

static void count_artist(hmap_t *artists, Arena *A, const char *artist)
{
    if (!artist)
        return;
    // trim + lowercase para arena direto
    const char *s = artist;
    while (*s && isspace((unsigned char)*s))
        s++;
    const char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1]))
        e--;
    if (e <= s)
        return;
    size_t n = (size_t)(e - s);
    char *k = (char *)arena_alloc(A, n + 1);
    for (size_t i = 0; i < n; ++i)
    {
        unsigned char c = (unsigned char)s[i];
        k[i] = (char)tolower(c);
    }
    k[n] = '\0';
    hmap_add_intern(artists, A, k, 1);
}

// ============================ MPI Protocol (buffer único) ============================

#define TAG_DATA 1
#define TAG_DONE 2

// Pacote: [int a_len][int t_len][a_bytes][t_bytes]
static void send_record_packed(int dest, const record_t *r)
{
    int a_len = (int)strlen(r->artist);
    int t_len = (int)strlen(r->text);
    size_t total = sizeof(int) * 2 + (size_t)a_len + (size_t)t_len;
    unsigned char *buf = (unsigned char *)malloc(total);
    if (!buf)
        die("send_record_packed oom");
    unsigned char *p = buf;
    memcpy(p, &a_len, sizeof(int));
    p += sizeof(int);
    memcpy(p, &t_len, sizeof(int));
    p += sizeof(int);
    if (a_len)
    {
        memcpy(p, r->artist, a_len);
        p += a_len;
    }
    if (t_len)
    {
        memcpy(p, r->text, t_len);
        p += t_len;
    }
    MPI_Send(buf, (int)total, MPI_CHAR, dest, TAG_DATA, MPI_COMM_WORLD);
    free(buf);
}

static void send_done(int dest)
{
    int end_marker = -1;
    MPI_Send(&end_marker, 1, MPI_INT, dest, TAG_DONE, MPI_COMM_WORLD);
}

// ============================ Master & Worker ============================

static void master_loop(const char *csv_path, int world_size, int top_k)
{
    FILE *f = fopen(csv_path, "rb");
    if (!f)
        die("não consegui abrir o CSV");

    // header
    record_t hdr = {0};
    if (!read_csv_record(f, &hdr))
        die("CSV vazio?");
    record_free(&hdr);

    int workers = world_size - 1;
    int next = 1;

    record_t rec = {0};
    while (read_csv_record(f, &rec))
    {
        if (!rec.artist)
            rec.artist = strdup("");
        if (!rec.text)
            rec.text = strdup("");
        send_record_packed(next, &rec);
        record_free(&rec);
        rec.artist = rec.song = rec.link = rec.text = NULL;
        next++;
        if (next > workers)
            next = 1;
    }
    fclose(f);

    for (int d = 1; d <= workers; ++d)
        send_done(d);

    // Recebe agregados
    // Observação: totals também podem usar arena (menos malloc). Vamos usar.
    Arena *A_total = arena_new(1 << 20);
    hmap_t *words_total = hmap_new_noown(1 << 17); // maior pré-capacidade
    hmap_t *artists_total = hmap_new_noown(1 << 15);

    for (int src = 1; src <= workers; ++src)
    {
        MPI_Status st;
        // words
        unsigned long long blen = 0ULL;
        MPI_Recv(&blen, 1, MPI_UNSIGNED_LONG_LONG, src, 100, MPI_COMM_WORLD, &st);
        void *buf = malloc((size_t)blen);
        if (!buf)
            die("oom recv words");
        MPI_Recv(buf, (int)blen, MPI_CHAR, src, 101, MPI_COMM_WORLD, &st);
        // merge em totals, mas interning na arena total
        const unsigned char *p = (const unsigned char *)buf;
        unsigned int cnt = *(unsigned int *)p;
        p += sizeof(unsigned int);
        for (unsigned int i = 0; i < cnt; ++i)
        {
            unsigned int sl = *(unsigned int *)p;
            p += sizeof(unsigned int);
            char *key = arena_strndup(A_total, (const char *)p, sl);
            p += sl;
            long long val;
            memcpy(&val, p, sizeof(long long));
            p += sizeof(long long);
            hmap_add_intern(words_total, A_total, key, val);
        }
        free(buf);

        // artists
        blen = 0ULL;
        MPI_Recv(&blen, 1, MPI_UNSIGNED_LONG_LONG, src, 200, MPI_COMM_WORLD, &st);
        buf = malloc((size_t)blen);
        if (!buf)
            die("oom recv artists");
        MPI_Recv(buf, (int)blen, MPI_CHAR, src, 201, MPI_COMM_WORLD, &st);
        p = (const unsigned char *)buf;
        cnt = *(unsigned int *)p;
        p += sizeof(unsigned int);
        for (unsigned int i = 0; i < cnt; ++i)
        {
            unsigned int sl = *(unsigned int *)p;
            p += sizeof(unsigned int);
            char *key = arena_strndup(A_total, (const char *)p, sl);
            p += sl;
            long long val;
            memcpy(&val, p, sizeof(long long));
            p += sizeof(long long);
            hmap_add_intern(artists_total, A_total, key, val);
        }
        free(buf);
    }

    // Escreve saídas
    // 1) word_counts.csv
    {
        FILE *wf = fopen("word_counts.csv", "wb");
        if (!wf)
            die("não consegui criar word_counts.csv");
        fprintf(wf, "word,count\n");
        if (top_k > 0 && (size_t)top_k < words_total->size)
        {
            // heap min de tamanho top_k
            heap_item *H = (heap_item *)malloc(sizeof(heap_item) * top_k);
            int hn = 0;
            for (size_t i = 0; i < words_total->cap; ++i)
                if (words_total->a[i].used == 1)
                {
                    long long v = words_total->a[i].val;
                    char *k = words_total->a[i].key;
                    if (hn < top_k)
                    {
                        H[hn++] = (heap_item){v, k};
                        heap_up(H, hn - 1);
                    }
                    else if (v > H[0].val)
                    {
                        H[0] = (heap_item){v, k};
                        heap_down(H, hn, 0);
                    }
                }
            // ordenar heap para saída decrescente
            // (heap é min-heap; ordene por valor desc via qsort)
            pair_t *out = (pair_t *)malloc(sizeof(pair_t) * hn);
            for (int i = 0; i < hn; ++i)
            {
                out[i].key = H[i].key;
                out[i].val = H[i].val;
            }
            qsort(out, hn, sizeof(pair_t), pair_cmp_desc);
            for (int i = 0; i < hn; ++i)
                fprintf(wf, "\"%s\",%lld\n", out[i].key, out[i].val);
            free(out);
            free(H);
        }
        else
        {
            size_t n;
            pair_t *ps = hmap_to_pairs(words_total, &n);
            qsort(ps, n, sizeof(pair_t), pair_cmp_desc);
            for (size_t i = 0; i < n; ++i)
                fprintf(wf, "\"%s\",%lld\n", ps[i].key, ps[i].val);
            free(ps);
        }
        fclose(wf);
    }
    // 2) artist_song_counts.csv
    {
        FILE *af = fopen("artist_song_counts.csv", "wb");
        if (!af)
            die("não consegui criar artist_song_counts.csv");
        fprintf(af, "artist,total_songs\n");
        if (top_k > 0 && (size_t)top_k < artists_total->size)
        {
            heap_item *H = (heap_item *)malloc(sizeof(heap_item) * top_k);
            int hn = 0;
            for (size_t i = 0; i < artists_total->cap; ++i)
                if (artists_total->a[i].used == 1)
                {
                    long long v = artists_total->a[i].val;
                    char *k = artists_total->a[i].key;
                    if (hn < top_k)
                    {
                        H[hn++] = (heap_item){v, k};
                        heap_up(H, hn - 1);
                    }
                    else if (v > H[0].val)
                    {
                        H[0] = (heap_item){v, k};
                        heap_down(H, hn, 0);
                    }
                }
            pair_t *out = (pair_t *)malloc(sizeof(pair_t) * hn);
            for (int i = 0; i < hn; ++i)
            {
                out[i].key = H[i].key;
                out[i].val = H[i].val;
            }
            qsort(out, hn, sizeof(pair_t), pair_cmp_desc);
            for (int i = 0; i < hn; ++i)
                fprintf(af, "\"%s\",%lld\n", out[i].key, out[i].val);
            free(out);
            free(H);
        }
        else
        {
            size_t n;
            pair_t *ps = hmap_to_pairs(artists_total, &n);
            qsort(ps, n, sizeof(pair_t), pair_cmp_desc);
            for (size_t i = 0; i < n; ++i)
                fprintf(af, "\"%s\",%lld\n", ps[i].key, ps[i].val);
            free(ps);
        }
        fclose(af);
    }

    hmap_free(words_total);
    hmap_free(artists_total);
    arena_free(A_total);

    printf("Pronto!\n- word_counts.csv\n- artist_song_counts.csv\n");
}

static void worker_loop(void)
{
    // arenas grandes para minimizar alocações
    Arena *A = arena_new(1 << 20); // 1MB chunks
    hmap_t *words = hmap_new_noown(1 << 15);
    hmap_t *artists = hmap_new_noown(1 << 13);

    for (;;)
    {
        MPI_Status st;
        // Espera por qualquer mensagem do master
        MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
        if (st.MPI_TAG == TAG_DONE)
        {
            int dummy;
            MPI_Recv(&dummy, 1, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            break;
        }
        // TAG_DATA: recebe o pacote inteiro de uma vez
        int count;
        MPI_Get_count(&st, MPI_CHAR, &count);
        unsigned char *buf = (unsigned char *)malloc((size_t)count);
        if (!buf)
            die("worker recv oom");
        MPI_Recv(buf, count, MPI_CHAR, 0, TAG_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        unsigned char *p = buf;
        int a_len, t_len;
        memcpy(&a_len, p, sizeof(int));
        p += sizeof(int);
        memcpy(&t_len, p, sizeof(int));
        p += sizeof(int);

        const char *a_ptr = (const char *)p;
        p += a_len;
        const char *t_ptr = (const char *)p;
        (void)t_ptr; // p+=t_len; (não precisa)

        // Conta artista e palavras usando arena (chaves internadas)
        // artista
        if (a_len > 0)
        {
            // trim+lower direto da janela a_ptr..a_ptr+a_len
            const char *s = a_ptr;
            const char *se = a_ptr + a_len;
            while (s < se && isspace((unsigned char)*s))
                s++;
            while (se > s && isspace((unsigned char)se[-1]))
                se--;
            if (se > s)
            {
                size_t n = (size_t)(se - s);
                char *k = (char *)arena_alloc(A, n + 1);
                for (size_t i = 0; i < n; ++i)
                    k[i] = (char)tolower((unsigned char)s[i]);
                k[n] = '\0';
                hmap_add_intern(artists, A, k, 1);
            }
        }

        // palavras (tokeniza cópia normalizada)
        if (t_len > 0)
        {
            char *tmp = (char *)malloc((size_t)t_len + 1);
            if (!tmp)
                die("tmp alloc");
            memcpy(tmp, t_ptr, (size_t)t_len);
            tmp[t_len] = '\0';
            normalize_inplace(tmp);
            char *q = tmp;
            while (*q)
            {
                while (*q == ' ')
                    q++;
                if (!*q)
                    break;
                char *s = q;
                while (*q && *q != ' ')
                    q++;
                char saved = *q;
                *q = '\0';
                if (*s)
                    hmap_add_intern(words, A, s, 1);
                *q = saved;
            }
            free(tmp);
        }

        free(buf);
    }

    // envia agregados
    size_t blen;
    void *buf = hmap_serialize(words, &blen);
    unsigned long long u = (unsigned long long)blen;
    MPI_Send(&u, 1, MPI_UNSIGNED_LONG_LONG, 0, 100, MPI_COMM_WORLD);
    MPI_Send(buf, (int)blen, MPI_CHAR, 0, 101, MPI_COMM_WORLD);
    free(buf);

    buf = hmap_serialize(artists, &blen);
    u = (unsigned long long)blen;
    MPI_Send(&u, 1, MPI_UNSIGNED_LONG_LONG, 0, 200, MPI_COMM_WORLD);
    MPI_Send(buf, (int)blen, MPI_CHAR, 0, 201, MPI_COMM_WORLD);
    free(buf);

    hmap_free(words);
    hmap_free(artists);
    arena_free(A);
}

// ============================ CLI & main ============================

static void usage(void)
{
    fprintf(stderr,
            "Uso:\n"
            "  mpiexec -n <N> spotify_mpi --csv <arquivo.csv> [--top K]\n\n"
            "Exemplos:\n"
            "  mpiexec -n 8 spotify_mpi --csv spotify.csv --top 100\n");
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank = 0, world = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    if (world < 2)
    {
        if (rank == 0)
            fprintf(stderr, "Precisa de pelo menos 2 processos (1 master + >=1 worker).\n");
        MPI_Finalize();
        return 1;
    }

    const char *csv_path = NULL;
    int top_k = 0;
    for (int i = 1; i < argc; ++i)
    {
        if ((strcmp(argv[i], "--csv") == 0 || strcmp(argv[i], "-f") == 0) && i + 1 < argc)
        {
            csv_path = argv[++i];
        }
        else if (strcmp(argv[i], "--top") == 0 && i + 1 < argc)
        {
            top_k = atoi(argv[++i]);
        }
    }
    if (!csv_path)
    {
        if (rank == 0)
            usage();
        MPI_Finalize();
        return 2;
    }

    if (rank == 0)
        master_loop(csv_path, world, top_k);
    else
        worker_loop();

    MPI_Finalize();
    return 0;
}
