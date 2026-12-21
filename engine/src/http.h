// A minimal HTTP/1.1 server for the engine's OpenAI-compatible endpoints: one
// connection at a time, as llama-server with one slot serves one request at a time, each request
// read whole (Content-Length bodies only) and answered with Connection: close.
//
// It has no authentication, so it guards the machine instead: it listens on loopback addresses
// only, answers only requests whose Host names it (DNS rebinding), takes POST bodies only as
// application/json (cross-site form posts), and gives each request one deadline for its reading
// and for each write, so no client can hold the only slot.
#pragma once

#include <stddef.h>

typedef struct {
    int fd;
    char method[8];
    char path[256];  // without the query string
    char *body;      // NUL terminated
    size_t body_n;
} magma_http_req;

typedef struct {
    int fd;         // the listening socket
    int port;       // the bound port (the kernel's pick when 0 was asked)
    char host[64];  // the loopback address listened on
    int timeout_s;  // the deadline for reading a whole request, and the limit on each write
    int docker;     // Host may also be host.docker.internal (serve --docker); set after listening
} magma_http_server;

#define MAGMA_HTTP_MAX_HEADER (64 * 1024)
#define MAGMA_HTTP_MAX_BODY (64u * 1024 * 1024)
#define MAGMA_HTTP_TIMEOUT_S 30

// Listens on host:port, host a 127.x.x.x address: 0, or -1 with the reason in err.
int magma_http_listen(magma_http_server *srv, const char *host, int port, int timeout_s, char *err, size_t err_len);
void magma_http_close(magma_http_server *srv);
// Waits for the next connection and reads its request. 1 with the request in r; 0 when the wait
// was interrupted by a signal; -1 when the connection was dropped, too slow or its request was
// refused (answered with 400, 408, 411, 413, 415 or 431 when still possible), the reason in err
// and the connection already released.
int magma_http_next(const magma_http_server *srv, magma_http_req *r, char *err, size_t err_len);
// Waits at most timeout_ms for a connection, without accepting it: 1 when one waits (or the wait
// failed, so magma_http_next reports why), 0 when the time ran out, -1 when a signal interrupted it.
int magma_http_wait(const magma_http_server *srv, int timeout_ms);
// Writes a whole response and closes the connection. 0, or -1 when the client is gone.
int magma_http_reply(magma_http_req *r, int status, const char *content_type, const char *body, size_t n);
// Server-sent events: the header once, then each event as `data: <payload>\n\n`. 0, or -1 when
// the client is gone (the caller then stops generating, as llama-server does).
int magma_http_sse_begin(magma_http_req *r);
int magma_http_sse_send(magma_http_req *r, const char *payload, size_t n);
// An event with a name first, `event: <name>\n` (Anthropic's stream); a NULL name is sse_send.
int magma_http_sse_event(magma_http_req *r, const char *event, const char *payload, size_t n);
// 1 when the client has closed the connection or it failed, 0 while it is open: a look that never
// waits nor takes a byte (a peek of what is readable). A client that shuts its own writes after
// the request reads as gone.
int magma_http_gone(const magma_http_req *r);
// Closes the connection if still open and frees the body.
void magma_http_done(magma_http_req *r);
