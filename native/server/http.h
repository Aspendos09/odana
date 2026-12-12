// Minimal HTTP/1.1 server for the local OpenAI-compatible API (ARCHITECTURE
// 4.7): one thread, one request per connection (Connection: close), bodies by
// Content-Length, replies either whole or as a Server-Sent Events stream.
//
// Input: requests from 127.0.0.1 clients (Cline, Open WebUI, curl). Output:
// Request values to a handler, which answers through a Responder.
// Every reply carries Access-Control-Allow-Origin: * (browser clients);
// OPTIONS preflights get 204 here without reaching the handler.
// Leaves to others: routing and JSON (chat_api), TLS (not supported: local
// use only), keep-alive and pipelining (not needed by the clients).
//
// Extending: a second worker thread for /health while generating would go
// here; the engine itself serves one request at a time.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace odana::server::http {

struct Request {
  std::string method;  // "GET", "POST", ...
  std::string path;    // without the query string
  std::string body;
};

/// Writes one reply to a connection: either Send once, or BeginStream, any
/// number of Event calls and EndStream.
class Responder {
 public:
  explicit Responder(intptr_t socket) : socket_(socket) {}

  /// A complete reply with Content-Length.
  void Send(int status, std::string_view content_type, std::string_view body);
  /// Starts a text/event-stream reply (200).
  void BeginStream();
  /// One SSE event: "data: <data>\n\n". False once the client has gone.
  bool Event(std::string_view data);
  /// A named SSE event: "event: <name>\ndata: <data>\n\n" (Anthropic
  /// streams name every event).
  bool Event(std::string_view name, std::string_view data);
  void EndStream() {}
  /// False once the client has closed the connection (asked of the socket
  /// without waiting, a few microseconds) or a write failed. A client that
  /// closes only its sending side counts as gone.
  [[nodiscard]] bool alive() const;

 private:
  bool Write(std::string_view bytes);

  intptr_t socket_;
  mutable bool alive_ = true;  // alive() finds out
};

using Handler = std::function<void(const Request&, Responder&)>;
/// One short step of background work; false when none is left.
using IdleWork = std::function<bool()>;

class Server {
 public:
  Server() = default;
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  ~Server();

  /// Binds and listens on host:port (IPv4 dotted host). "" on success, else
  /// the reason.
  [[nodiscard]] std::string Listen(const std::string& host, uint16_t port);
  /// Accepts connections forever, one at a time. After a request, once no
  /// connection came for kIdleDelayMs, runs idle step by step until it has
  /// no more work or a connection waits.
  void Serve(const Handler& handler, const IdleWork& idle = {});

 private:
  /// Reads one request from client; false on a malformed or closed stream.
  static bool ReadRequest(intptr_t client, Request* request);

  intptr_t listener_ = -1;
};

}  // namespace odana::server::http
