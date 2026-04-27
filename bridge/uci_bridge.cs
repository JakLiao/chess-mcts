// uci_bridge.cs - UCI TCP Bridge for Windows Nibbler
// Bridges stdin/stdout UCI protocol to a remote TCP UCI engine.
// Usage: uci_bridge.exe <remote_ip> <port>
using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

class UciBridge
{
    private static TcpClient _client;
    private static NetworkStream _stream;
    private static bool _quitReceived = false;
    private static readonly object _consoleLock = new object();

    static int Main(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: uci_bridge.exe <remote_ip> <port>");
            Console.Error.WriteLine("Example: uci_bridge.exe 192.168.1.100 9876");
            return 1;
        }

        string host = args[0];
        int port;
        if (!int.TryParse(args[1], out port) || port <= 0 || port > 65535)
        {
            Console.Error.WriteLine("Error: Invalid port number.");
            return 1;
        }

        // Set UTF-8 encoding for stdin/stdout
        Console.InputEncoding = Encoding.UTF8;
        Console.OutputEncoding = Encoding.UTF8;

        try
        {
            Console.Error.WriteLine($"Connecting to {host}:{port}...");
            _client = new TcpClient();
            _client.Connect(host, port);
            _stream = _client.GetStream();
            Console.Error.WriteLine("Connected.");
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Connection failed: {ex.Message}");
            return 1;
        }

        // Start two forwarding threads
        var stdinToTcpCts = new CancellationTokenSource();
        var tcpToStdoutCts = new CancellationTokenSource();

        Task stdinTask = Task.Run(() => ForwardStdinToTcp(stdinToTcpCts.Token));
        Task stdoutTask = Task.Run(() => ForwardTcpToStdout(tcpToStdoutCts.Token));

        // Wait for either forwarding to finish (usually tcp→stdout ends when engine closes)
        try
        {
            Task.WaitAny(stdinTask, stdoutTask);
        }
        catch (AggregateException) { }

        // Signal stop
        stdinToTcpCts.Cancel();
        tcpToStdoutCts.Cancel();

        // Ensure streams are closed
        try { _stream.Close(); } catch { }
        try { _client.Close(); } catch { }

        return 0;
    }

    /// <summary>
    /// Reads from stdin (UCI commands from GUI) and forwards to TCP socket.
    /// Also watches for "quit" command to trigger graceful shutdown.
    /// </summary>
    private static void ForwardStdinToTcp(CancellationToken ct)
    {
        var reader = Console.In;
        var buffer = new char[4096];
        var sb = new StringBuilder();

        try
        {
            while (!ct.IsCancellationRequested)
            {
                // Use Read with timeout so we can check cancellation periodically
                var task = reader.ReadAsync(buffer, 0, buffer.Length);
                if (!task.Wait(TimeSpan.FromMilliseconds(500)) || ct.IsCancellationRequested)
                    continue;

                int charsRead = task.Result;
                if (charsRead == 0)
                    break; // EOF

                for (int i = 0; i < charsRead; i++)
                {
                    char c = buffer[i];
                    if (c == '\n' || c == '\r')
                    {
                        string line = sb.ToString().TrimEnd('\r', '\n');
                        sb.Clear();

                        if (string.IsNullOrEmpty(line))
                            continue;

                        // Forward to TCP
                        byte[] data = Encoding.UTF8.GetBytes(line + "\n");
                        _stream.Write(data, 0, data.Length);

                        // Check for quit
                        if (line == "quit")
                        {
                            _quitReceived = true;
                            // Give the engine a moment to process before we exit
                            Thread.Sleep(200);
                            return;
                        }
                    }
                    else
                    {
                        sb.Append(c);
                    }
                }
            }
        }
        catch (IOException) { }
        catch (ObjectDisposedException) { }
        catch (Exception ex)
        {
            lock (_consoleLock)
            {
                Console.Error.WriteLine($"[stdin→tcp] Error: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Reads from TCP socket and writes to stdout (UCI responses to GUI).
    /// </summary>
    private static void ForwardTcpToStdout(CancellationToken ct)
    {
        var buffer = new byte[8192];
        var stringBuilder = new StringBuilder();

        try
        {
            while (!ct.IsCancellationRequested && _stream.CanRead)
            {
                if (!_stream.DataAvailable && !ct.IsCancellationRequested)
                {
                    Thread.Sleep(10);
                    continue;
                }

                int bytesRead;
                try
                {
                    bytesRead = _stream.Read(buffer, 0, buffer.Length);
                }
                catch (IOException)
                {
                    break; // Connection closed
                }

                if (bytesRead == 0)
                    break; // Connection closed gracefully

                string text = Encoding.UTF8.GetString(buffer, 0, bytesRead);
                stringBuilder.Append(text);

                // Process complete lines
                string content = stringBuilder.ToString();
                int newlineIdx;
                while ((newlineIdx = content.IndexOf('\n')) >= 0)
                {
                    string line = content.Substring(0, newlineIdx).TrimEnd('\r');
                    content = content.Substring(newlineIdx + 1);
                    stringBuilder.Clear();
                    stringBuilder.Append(content);

                    if (!string.IsNullOrEmpty(line))
                    {
                        Console.WriteLine(line);
                    }
                }
            }
        }
        catch (IOException) { }
        catch (ObjectDisposedException) { }
        catch (Exception ex)
        {
            lock (_consoleLock)
            {
                Console.Error.WriteLine($"[tcp→stdout] Error: {ex.Message}");
            }
        }
    }
}
