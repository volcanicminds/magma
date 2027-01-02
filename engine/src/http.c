#include "http.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include "gguf.h"

int magma_http_listen(magma_http_server *srv, const char *host, int port, int timeout_s, char *err, size_t err_len) {
    memset(srv, 0, sizeof *srv);
    srv->fd = -1;
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    if (port < 0 || port > 65535 || timeout_s <= 0 || strlen(host) >= sizeof srv->host ||
        inet_pton(AF_INET, host, &a.sin_addr) != 1) {
        magma_errf(err, err_len, "%s:%d is not an IPv4 address and port", host, port);
        return -1;
    }
    // No authentication: anyone who can connect can use the model, so only this machine may.
    if (ntohl(a.sin_addr.s_addr) >> 24 != 127) {
        magma_errf(err, err_len, "%s is not a loopback address: the server has no authentication and listens on "
                 "127.x.x.x only", host);
        return -1;
    }
    const int fd = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    if (fd < 0) {
        magma_errf(err, err_len, "socket: %s", strerror(errno));
        return -1;
    }
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    socklen_t len = sizeof a;
    if (bind(fd, (struct sockaddr *)&a, sizeof a) != 0 || listen(fd, 16) != 0 ||
        getsockname(fd, (struct sockaddr *)&a, &len) != 0) {
        magma_errf(err, err_len, "%s:%d: %s", host, port, strerror(errno));
        close(fd);
        return -1;
    }
    srv->fd = fd;
    srv->port = ntohs(a.sin_port);
    strcpy(srv->host, host);
    srv->timeout_s = timeout_s;
    return 0;
}

void magma_http_close(magma_http_server *srv) {
    if (srv->fd >= 0) close(srv->fd);
    srv->fd = -1;
}

// The n parts of v in order, in as few packets as they fit: one call for all of them, more only after
// a short write. Changes v.
static int write_parts(int fd, struct iovec *v, int n) {
    while (n) {
        ssize_t w = v->iov_len ? writev(fd, v, n) : 0;
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 || (w == 0 && v->iov_len)) return -1;  // the client is gone, or stopped reading for the write timeout
        for (; n && (size_t)w >= v->iov_len; v++, n--) w -= (ssize_t)v->iov_len;
        if (n) {
            v->iov_base = (char *)v->iov_base + w;
            v->iov_len -= (size_t)w;
        }
    }
    return 0;
}

static struct iovec part(const char *p, size_t n) { return (struct iovec){(void *)(uintptr_t)p, n}; }

static int write_all(int fd, const char *p, size_t n) { return write_parts(fd, (struct iovec[]){part(p, n)}, 1); }

static const char *reason(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
    }
    return "Unknown";  // a status this file does not send
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

// read(2) that waits no later than deadline (now_s's clock): the bytes read, 0 at the end of the
// stream, -1 on an error, -2 once the deadline has passed.
static ssize_t read_by(int fd, char *p, size_t n, double deadline) {
    for (;;) {
        const double left = deadline - now_s();
        if (left <= 0) return -2;
        struct pollfd pfd = {.fd = fd, .events = POLLIN};
        const int ready = poll(&pfd, 1, (int)(left * 1000) + 1);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0) return -1;
        if (ready == 0) continue;  // the loop's deadline check decides
        const ssize_t got = read(fd, p, n);
        if (got < 0 && errno == EINTR) continue;
        return got;
    }
}

// The value of header `name` in the header block hdr (lines after the request line), copied into
// out; 0 when found.
static int header(const char *hdr, const char *name, char *out, size_t out_len) {
    const size_t n = strlen(name);
    for (const char *line = strstr(hdr, "\r\n"); line && line[2] != '\r'; line = strstr(line + 2, "\r\n")) {
        const char *s = line + 2;
        if (strncasecmp(s, name, n) != 0 || s[n] != ':') continue;
        s += n + 1;
        while (*s == ' ' || *s == '\t') s++;
        const char *e = strstr(s, "\r\n");
        size_t len = (size_t)(e - s);
        while (len && (s[len - 1] == ' ' || s[len - 1] == '\t')) len--;
        if (len >= out_len) len = out_len - 1;
        memcpy(out, s, len);
        out[len] = 0;
        return 0;
    }
    return -1;
}

// Whether a Host value names this server: its address or localhost, with or without its port, and
// host.docker.internal when srv->docker. A web page can reach a loopback server under a name it
// controls (DNS rebinding), and that name is what its requests carry in Host. Browsers resolve
// localhost to the loopback themselves; host.docker.internal, the name Docker Desktop gives a
// container for the Mac (Open WebUI's usual install), goes to the network's DNS on
// the Mac, which a hostile network answers as it likes, so it is trusted only on request.
static int host_ok(const magma_http_server *srv, const char *v) {
    const char *const names[3] = {srv->host, "localhost", "host.docker.internal"};
    for (int i = 0; i < 2 + (srv->docker != 0); i++) {
        const size_t n = strlen(names[i]);
        if (strncasecmp(v, names[i], n) != 0) continue;
        if (!v[n]) return 1;
        char *e;
        if (v[n] == ':' && isdigit((unsigned char)v[n + 1]) && strtol(v + n + 1, &e, 10) == srv->port && !*e) return 1;
    }
    return 0;
}

// Whether a Content-Type value is JSON. A browser sends a cross-site POST without asking the
// server first only for form and plain-text types, so requiring JSON refuses what a web page could
// send unseen (CSRF).
static int json_type(const char *v) {
    static const char want[] = "application/json";
    if (strncasecmp(v, want, sizeof want - 1) != 0) return 0;
    const char *s = v + sizeof want - 1;
    while (*s == ' ' || *s == '\t') s++;
    return !*s || *s == ';';
}

static int send_reply(int fd, int status, const char *content_type, const char *body, size_t n) {
    char head[256];
    const int h = snprintf(head, sizeof head,
                           "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                           status, reason(status), content_type, n);
    return write_parts(fd, (struct iovec[]){part(head, (size_t)h), part(body, n)}, 2);
}

// How long a refused request's unread rest is read for, at most, and never past the request's deadline.
#define DRAIN_S 1.0

// Answers a request refused before it was read whole. A close with bytes unread resets the connection, and a
// client still sending loses the answer: the rest is read and dropped first, until the client closes.
static int refuse(magma_http_req *r, double deadline, int status, const char *why, char *err, size_t err_len) {
    char body[256], rest[16384];
    const int n = snprintf(body, sizeof body, "{\"error\":{\"code\":%d,\"message\":\"%s\",\"type\":\"invalid_request_error\"}}",
                           status, why);
    if (send_reply(r->fd, status, "application/json; charset=utf-8", body, (size_t)n) == 0 && shutdown(r->fd, SHUT_WR) == 0) {
        const double by = fmin(deadline, now_s() + DRAIN_S);
        while (read_by(r->fd, rest, sizeof rest, by) > 0) {}
    }
    close(r->fd);
    r->fd = -1;
    magma_errf(err, err_len, "%s", why);
    return -1;
}

// Reads the request on the accepted connection r->fd: 1, or -1 with the reason in err and the
// connection and body left for the caller to release.
static int read_request(const magma_http_server *srv, magma_http_req *r, char *err, size_t err_len) {
    // One deadline for the whole request: a timeout per read would let a client sending a byte at a
    // time hold the only slot for as long as it likes.
    const double deadline = now_s() + srv->timeout_s;
    const struct timeval tv = {srv->timeout_s, 0};
    setsockopt(r->fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);  // nor may a client that stops reading
    const int on = 1;
    setsockopt(r->fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
    char too_slow[64];
    snprintf(too_slow, sizeof too_slow, "request not read within %d s", srv->timeout_s);
    // The header block, then whatever of the body came with it.
    char buf[MAGMA_HTTP_MAX_HEADER + 1];
    size_t n = 0;
    char *end = NULL;
    while (!end) {
        if (n == MAGMA_HTTP_MAX_HEADER) return refuse(r, deadline, 431, "request header too large", err, err_len);
        const ssize_t got = read_by(r->fd, buf + n, MAGMA_HTTP_MAX_HEADER - n, deadline);
        if (got == -2) return refuse(r, deadline, 408, too_slow, err, err_len);
        if (got <= 0) return magma_errf(err, err_len, "connection closed before the request was read"), -1;
        n += (size_t)got;
        buf[n] = 0;
        end = strstr(buf, "\r\n\r\n");
    }
    char target[1024];
    if (sscanf(buf, "%7s %1023s HTTP/1.%*c", r->method, target) != 2)
        return refuse(r, deadline, 400, "malformed request line", err, err_len);
    target[strcspn(target, "?")] = 0;
    if (strlen(target) >= sizeof r->path) return refuse(r, deadline, 404, "path too long", err, err_len);
    strcpy(r->path, target);
    end[2] = 0;  // the header block ends at its last CRLF
    char value[256];
    if (header(buf, "Host", value, sizeof value) != 0 || !host_ok(srv, value))
        return refuse(r, deadline, 400, "the Host header must name the server's address or localhost "
                              "(host.docker.internal needs serve --docker)", err, err_len);
    if (header(buf, "Transfer-Encoding", value, sizeof value) == 0)
        return refuse(r, deadline, 411, "chunked request bodies are not supported: send Content-Length", err, err_len);
    const int post = strcmp(r->method, "POST") == 0;
    if (post && (header(buf, "Content-Type", value, sizeof value) != 0 || !json_type(value)))
        return refuse(r, deadline, 415, "POST bodies must be sent as Content-Type: application/json", err, err_len);
    unsigned long long len = 0;
    if (header(buf, "Content-Length", value, sizeof value) == 0) {
        char *e;
        errno = 0;
        len = strtoull(value, &e, 10);
        if (errno || e == value || *e || !isdigit((unsigned char)value[0]))
            return refuse(r, deadline, 400, "invalid Content-Length", err, err_len);
    } else if (post) {
        return refuse(r, deadline, 411, "POST without Content-Length", err, err_len);
    }
    if (len > MAGMA_HTTP_MAX_BODY) return refuse(r, deadline, 413, "request body too large", err, err_len);
    if (header(buf, "Expect", value, sizeof value) == 0 && strcasecmp(value, "100-continue") == 0 &&
        write_all(r->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25) != 0)
        return magma_errf(err, err_len, "connection closed before the request was read"), -1;
    const size_t head = (size_t)(end + 4 - buf), have = n - head;
    if (!(r->body = malloc(len + 1))) return refuse(r, deadline, 500, "out of memory", err, err_len);
    const size_t first = have < len ? have : (size_t)len;  // a client sending more than it declared: cut
    memcpy(r->body, buf + head, first);
    r->body_n = first;
    while (r->body_n < len) {
        const ssize_t got = read_by(r->fd, r->body + r->body_n, (size_t)len - r->body_n, deadline);
        if (got == -2) return refuse(r, deadline, 408, too_slow, err, err_len);
        if (got <= 0)
            return magma_errf(err, err_len, "connection closed before the body was read (%zu of %llu bytes)", r->body_n,
                            len), -1;
        r->body_n += (size_t)got;
    }
    r->body[r->body_n] = 0;
    return 1;
}

int magma_http_wait(const magma_http_server *srv, int timeout_ms) {
    struct pollfd p = {.fd = srv->fd, .events = POLLIN};
    const int n = poll(&p, 1, timeout_ms);
    if (n < 0 && errno == EINTR) return -1;
    return n != 0;
}

int magma_http_next(const magma_http_server *srv, magma_http_req *r, char *err, size_t err_len) {
    memset(r, 0, sizeof *r);
    r->fd = accept(srv->fd, NULL, NULL);
    if (r->fd < 0) {
        const int e = errno;
        r->fd = -1;
        if (e == EINTR) return 0;
        magma_errf(err, err_len, "accept: %s", strerror(e));
        // Out of descriptors or buffers the pending connection stays queued and accept fails again at
        // once: wait instead of spinning.
        if (e == EMFILE || e == ENFILE || e == ENOBUFS || e == ENOMEM) nanosleep(&(struct timespec){0, 100000000}, NULL);
        return -1;
    }
    const int rc = read_request(srv, r, err, err_len);
    if (rc < 0) magma_http_done(r);  // every failure releases the connection and the body here
    return rc;
}

int magma_http_reply(magma_http_req *r, int status, const char *content_type, const char *body, size_t n) {
    const int rc = r->fd >= 0 ? send_reply(r->fd, status, content_type, body, n) : -1;
    if (r->fd >= 0) close(r->fd);
    r->fd = -1;
    return rc;
}

int magma_http_sse_begin(magma_http_req *r) {
    static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                               "Connection: close\r\n\r\n";
    return r->fd >= 0 && write_all(r->fd, head, sizeof head - 1) == 0 ? 0 : -1;
}

int magma_http_sse_send(magma_http_req *r, const char *payload, size_t n) { return magma_http_sse_event(r, NULL, payload, n); }

int magma_http_sse_event(magma_http_req *r, const char *event, const char *payload, size_t n) {
    if (r->fd < 0) return -1;
    struct iovec v[] = {part("event: ", 7), part(event, event ? strlen(event) : 0), part("\ndata: ", 7), part(payload, n),
                        part("\n\n", 2)};
    if (event) return write_parts(r->fd, v, 5);
    v[2] = part("data: ", 6);
    return write_parts(r->fd, v + 2, 3);
}

int magma_http_gone(const magma_http_req *r) {
    if (r->fd < 0) return 1;
    struct pollfd p = {.fd = r->fd, .events = POLLIN};
    if (poll(&p, 1, 0) <= 0) return 0;  // nothing to read, or a signal: open
    if (p.revents & (POLLERR | POLLNVAL)) return 1;
    char c;
    const ssize_t got = recv(r->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

void magma_http_done(magma_http_req *r) {
    if (r->fd >= 0) close(r->fd);
    r->fd = -1;
    free(r->body);
    r->body = NULL;
}
