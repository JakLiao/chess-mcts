// Copyright 2026 JakLiao
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// uci_bridge.cs - UCI TCP Bridge for Windows Nibbler
// Fixed version: uses binary stdout writes to avoid console buffering issues
//
// Bridges stdin/stdout UCI protocol to a remote TCP UCI engine.
// Usage: uci_bridge.exe <remote_ip> <port>
//
// Key fix: Use raw binary writes to stdout (Console.OpenStandardOutput)
// instead of Console.WriteLine, which can have buffering issues with
// redirected pipes on Windows.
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
    private static volatile bool _quitReceived = false;
    private static readonly object _errLock = new object();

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

        // Use binary stdout to avoid Console.WriteLine buffering issues
        // with redirected pipes on Windows.
        Stream binaryOut = Console.OpenStandardOutput();
        Stream binaryIn = Console.OpenStandardInput();

        try
        {
            Console.Error.WriteLine($"[bridge] Connecting to {host}:{port}...");
            _client = new TcpClient();
            _client.NoDelay = true;  // Disable Nagle for low latency
            _client.Connect(host, port);
            _stream = _client.GetStream();
            Console.Error.WriteLine("[bridge] Connected.");
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[bridge] Connection failed: {ex.Message}");
            return 1;
        }

        // Launch two forwarding threads
        var stdinCts = new CancellationTokenSource();
        var tcpCts = new CancellationTokenSource();

        Task tcpToOutTask = Task.Run(() => TcpToStdout(binaryOut, tcpCts.Token));
        Task stdinToTcpTask = Task.Run(() => StdinToTcp(binaryIn, stdinCts.Token));

        // Wait for either to finish
        try
        {
            Task.WaitAny(tcpToOutTask, stdinToTcpTask);
        }
        catch (AggregateException) { }

        // Signal stop
        stdinCts.Cancel();
        tcpCts.Cancel();

        // Ensure streams are closed
        try { _stream.Close(); } catch { }
        try { _client.Close(); } catch { }
        try { binaryOut.Close(); } catch { }
        try { binaryIn.Close(); } catch { }

        return 0;
    }

    /// <summary>
    /// Read UCI commands from binary stdin and forward to TCP socket.
    /// Handles both \n and \r\n line endings.
    /// </summary>
    private static void StdinToTcp(Stream binaryIn, CancellationToken ct)
    {
        byte[] buf = new byte[4096];
        var line = new StringBuilder();

        try
        {
            while (!ct.IsCancellationRequested)
            {
                // Poll stdin with timeout so we can check cancellation
                var readTask = binaryIn.ReadAsync(buf, 0, buf.Length, ct);
                if (!readTask.Wait(200) && !ct.IsCancellationRequested)
                    continue;

                if (ct.IsCancellationRequested)
                    break;

                int n = readTask.Result;
                if (n == 0)
                    break;  // EOF

                for (int i = 0; i < n; i++)
                {
                    byte b = buf[i];
                    if (b == '\n')
                    {
                        string s = line.ToString();
                        line.Clear();

                        if (string.IsNullOrEmpty(s))
                            continue;

                        // Forward line to TCP
                        byte[] data = Encoding.UTF8.GetBytes(s + "\n");
                        _stream.Write(data, 0, data.Length);

                        if (s == "quit")
                        {
                            _quitReceived = true;
                            Thread.Sleep(100);
                            return;
                        }
                    }
                    else if (b != '\r')
                    {
                        line.Append((char)b);
                    }
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (IOException) { }
        catch (Exception ex)
        {
            lock (_errLock)
            {
                Console.Error.WriteLine($"[bridge stdin→tcp] Error: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Read from TCP socket and write lines to binary stdout.
    /// Uses raw binary writes (bypassing Console.TextWriter) to avoid
    /// buffering issues with Windows named pipes.
    /// </summary>
    private static void TcpToStdout(Stream binaryOut, CancellationToken ct)
    {
        byte[] buf = new byte[8192];
        var line = new StringBuilder();
        var lineBytes = new byte[1024];  // Max line length

        try
        {
            while (!ct.IsCancellationRequested && _stream.CanRead)
            {
                // Check if data is available
                if (!_stream.DataAvailable)
                {
                    Thread.Sleep(5);
                    continue;
                }

                int n;
                try
                {
                    n = _stream.Read(buf, 0, buf.Length);
                }
                catch (IOException)
                {
                    break;  // Connection closed
                }

                if (n == 0)
                    break;  // EOF

                // Process each byte, accumulate into lines
                for (int i = 0; i < n; i++)
                {
                    byte b = buf[i];
                    if (b == '\n')
                    {
                        // Emit the complete line to stdout as UTF-8 bytes + newline
                        string lineStr = line.ToString();
                        line.Clear();

                        if (!string.IsNullOrEmpty(lineStr))
                        {
                            byte[] lineBytesOut = Encoding.UTF8.GetBytes(lineStr + "\n");
                            binaryOut.Write(lineBytesOut, 0, lineBytesOut.Length);
                            binaryOut.Flush();  // Critical: ensure immediate delivery to pipe
                        }
                    }
                    else if (b != '\r')
                    {
                        if (line.Length < 1024)
                            line.Append((char)b);
                    }
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (IOException) { }
        catch (Exception ex)
        {
            lock (_errLock)
            {
                Console.Error.WriteLine($"[bridge tcp→stdout] Error: {ex.Message}");
            }
        }
    }
}
