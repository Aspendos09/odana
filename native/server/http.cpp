// Minimal HTTP/1.1 server (see http.h). POSIX sockets on Linux, Winsock on
// Windows; the differences live in the Sock* helpers at the top.

#include "server/http.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include "engine/runtime_config.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace odana::server::http {
namespace {

// Largest request accepted: chat histories of 128K tokens are a few MB.
constexpr size_t kMaxRequestBytes = size_t(64) << 20;
constexpr size_t kReadChunk = 64 * 1024;
constexpr int kListenBacklog = 16;
constexpr int kSocketTimeoutMs = 30000;  // prevents a stalled peer locking up
// Quiet time before idle work: an agent's next request usually follows its
// tool call within this, and then nothing needs to be interrupted.
constexpr int kIdleDelayMs = 2000;

int IdleDelayMs() {
  return int(engine::EnvIntStrict("ODANA_IDLE_DELAY_MS", kIdleDelayMs, 10, 60000));
}

void SetSocketTimeouts(intptr_t s, int timeout_ms);

bool ParseContentLengthStrict(std::string_view raw, size_t* out) {
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
    raw.remove_suffix(1);
  }
  if (raw.empty()) return false;
  size_t value = 0;
  for (char ch : raw) {
    if (ch < '0' || ch > '9') return false;
    const size_t digit = size_t(ch - '0');
    if (value > (kMaxRequestBytes - digit) / 10) return false;
    value = value * 10 + digit;
  }
  *out = value;
  return true;
}

#ifdef _WIN32
using SockHandle = SOCKET;
void SockClose(intptr_t s) { closesocket(SockHandle(s)); }
bool SockInit() {
  WSADATA data;
  return WSAStartup(MAKEWORD(2, 2), &data) == 0;
}
#else
using SockHandle = int;
void SockClose(intptr_t s) { close(int(s)); }
bool SockInit() { return true; }
#endif

long SockSend(intptr_t s, const char* data, size_t n) {
#ifdef _WIN32
  return send(SockHandle(s), data, int(n), 0);
#else
  return send(int(s), data, n, MSG_NOSIGNAL);
#endif
}

void SetSocketTimeouts(intptr_t s, int timeout_ms) {
#ifdef _WIN32
  DWORD tv = DWORD(timeout_ms);
  setsockopt(SockHandle(s), SOL_SOCKET, SO_RCVTIMEO,
             reinterpret_cast<const char*>(&tv), sizeof(tv));
  setsockopt(SockHandle(s), SOL_SOCKET, SO_SNDTIMEO,
             reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
  timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
  setsockopt(int(s), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(int(s), SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

long SockRecv(intptr_t s, char* data, size_t n) {
#ifdef _WIN32
  return recv(SockHandle(s), data, int(n), 0);
#else
  return recv(int(s), data, n, 0);
#endif
}

/// Whether socket s has something to read (a connection on the listening
/// socket; data or the end of the stream on a client's), waiting up to
/// timeout_ms for it.
bool Readable(intptr_t s, int timeout_ms) {
#ifdef _WIN32
  WSAPOLLFD entry{SockHandle(s), POLLIN, 0};
  return WSAPoll(&entry, 1, timeout_ms) > 0;
#else
  pollfd entry{SockHandle(s), POLLIN, 0};
  return poll(&entry, 1, timeout_ms) > 0;
#endif
}

const char* Reason(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 204:
      return "No Content";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 413:
      return "Payload Too Large";
    case 500:
      return "Internal Server Error";
    case 501:
      return "Not Implemented";
    case 503:
      return "Service Unavailable";
    default:
      return "Status";
  }
}

constexpr std::string_view kCommonHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Connection: close\r\n";

/// Case-insensitive ASCII comparison of a header name.
bool SameName(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    char x = a[i], y = b[i];
    if (x >= 'A' && x <= 'Z') x = char(x - 'A' + 'a');
    if (y >= 'A' && y <= 'Z') y = char(y - 'A' + 'a');
    if (x != y) return false;
  }
  return true;
}

}  // namespace

bool Responder::alive() const {
  if (alive_ && Readable(socket_, 0)) {
    // Readable with nothing to read: the client closed (0) or reset (< 0).
    char byte;
#ifdef _WIN32
    alive_ = recv(SockHandle(socket_), &byte, 1, MSG_PEEK) > 0;
#else
    alive_ = recv(int(socket_), &byte, 1, MSG_PEEK | MSG_DONTWAIT) > 0;
#endif
  }
  return alive_;
}

bool Responder::Write(std::string_view bytes) {
  while (alive_ && !bytes.empty()) {
    const long sent = SockSend(socket_, bytes.data(), bytes.size());
    if (sent <= 0) {
      alive_ = false;
      break;
    }
    bytes.remove_prefix(size_t(sent));
  }
  return alive_;
}

void Responder::Send(int status, std::string_view content_type,
                     std::string_view body) {
  std::string head =
      "HTTP/1.1 " + std::to_string(status) + " " + Reason(status) + "\r\n";
  head += kCommonHeaders;
  if (!content_type.empty()) {
    head += "Content-Type: ";
    head += content_type;
    head += "\r\n";
  }
  head += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
  Write(head);
  Write(body);
}

void Responder::BeginStream() {
  std::string head = "HTTP/1.1 200 OK\r\n";
  head += kCommonHeaders;
  head +=
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n\r\n";
  Write(head);
}

bool Responder::Event(std::string_view data) {
  std::string event = "data: ";
  event += data;
  event += "\n\n";
  return Write(event);
}

bool Responder::Event(std::string_view name, std::string_view data) {
  std::string event = "event: ";
  event += name;
  event += "\ndata: ";
  event += data;
  event += "\n\n";
  return Write(event);
}

Server::~Server() {
  if (listener_ >= 0) SockClose(listener_);
}

std::string Server::Listen(const std::string& host, uint16_t port) {
  if (!SockInit()) return "socket library did not start";
  const auto s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
#ifdef _WIN32
  if (s == INVALID_SOCKET) return "socket() failed";
#else
  if (s < 0) return "socket() failed";
#endif
  listener_ = intptr_t(s);
  int yes = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes),
             sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    SockClose(listener_);
    listener_ = -1;
    return "bad host address: " + host;
  }
  if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    SockClose(listener_);
    listener_ = -1;
    return "cannot bind " + host + ":" + std::to_string(port);
  }
  if (listen(s, kListenBacklog) != 0) {
    SockClose(listener_);
    listener_ = -1;
    return "listen() failed";
  }
  return "";
}

bool Server::ReadRequest(intptr_t client, Request* request) {
  SetSocketTimeouts(client, kSocketTimeoutMs);
  std::string data;
  size_t header_end = std::string::npos;
  size_t scan_from = 0;
  char chunk[kReadChunk];
  while (header_end == std::string::npos) {
    const long n = SockRecv(client, chunk, sizeof(chunk));
    if (n <= 0) return false;
    data.append(chunk, size_t(n));
    header_end = data.find("\r\n\r\n", scan_from);
    scan_from = data.size() > 3 ? data.size() - 3 : 0;
    if (data.size() > kMaxRequestBytes) return false;
  }
  // Request line: METHOD SP PATH SP VERSION.
  const size_t line_end = data.find("\r\n");
  const std::string_view line(data.data(), line_end);
  const size_t sp1 = line.find(' ');
  const size_t sp2 = line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
    return false;
  }
  request->method = std::string(line.substr(0, sp1));
  std::string_view path = line.substr(sp1 + 1, sp2 - sp1 - 1);
  if (const size_t q = path.find('?'); q != std::string_view::npos) {
    path = path.substr(0, q);
  }
  request->path = std::string(path);

  size_t content_length = 0;
  bool seen_content_length = false;
  bool chunked = false;
  for (size_t pos = line_end + 2; pos < header_end;) {
    const size_t end = data.find("\r\n", pos);
    const std::string_view header(data.data() + pos, end - pos);
    const size_t colon = header.find(':');
    if (colon != std::string_view::npos) {
      const std::string_view name = header.substr(0, colon);
      const std::string_view val = header.substr(colon + 1);
      if (SameName(name, "content-length")) {
        size_t parsed_len = 0;
        if (!ParseContentLengthStrict(val, &parsed_len)) return false;
        if (seen_content_length && parsed_len != content_length) return false;
        content_length = parsed_len;
        seen_content_length = true;
      } else if (SameName(name, "transfer-encoding") &&
                 val.find("chunked") != std::string_view::npos) {
        chunked = true;
      }
    }
    pos = end + 2;
  }
  if (chunked) {
    request->method = "__CHUNKED__";
    return true;
  }
  if (content_length > kMaxRequestBytes) return false;
  request->body = data.substr(header_end + 4);
  while (request->body.size() < content_length) {
    const long n = SockRecv(client, chunk, sizeof(chunk));
    if (n <= 0) return false;
    request->body.append(chunk, size_t(n));
  }
  request->body.resize(content_length);
  return true;
}

void Server::Serve(const Handler& handler, const IdleWork& idle) {
  bool idle_pending = false;  // set by each request
  const int idle_delay_ms = IdleDelayMs();
  for (;;) {
    if (idle && idle_pending && !Readable(listener_, idle_delay_ms)) {
      while ((idle_pending = idle()) && !Readable(listener_, 0)) {
      }
    }
    const auto client = accept(SockHandle(listener_), nullptr, nullptr);
#ifdef _WIN32
    if (client == INVALID_SOCKET) {
      const int err = WSAGetLastError();
      if (err == WSAEINVAL || err == WSAENOTSOCK || err == WSAEMFILE) break;
      continue;
    }
#else
    if (client < 0) {
      if (errno == EBADF || errno == EINVAL || errno == EMFILE ||
          errno == ENFILE) {
        break;
      }
      continue;
    }
#endif
    Request request;
    Responder responder{intptr_t(client)};
    if (!ReadRequest(intptr_t(client), &request)) {
      responder.Send(400, "text/plain", "malformed request");
    } else if (request.method == "__CHUNKED__") {
      responder.Send(501, "text/plain", "chunked transfer not supported");
    } else if (request.method == "OPTIONS") {
      responder.Send(204, "", "");
    } else {
      handler(request, responder);
    }
    SockClose(intptr_t(client));
    idle_pending = true;
  }
}

}  // namespace odana::server::http
