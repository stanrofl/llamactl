package instance

import (
	"errors"
	"fmt"
	"net"
	"syscall"
	"time"
)

// CheckPortAvailable verifies that the specified port is not already in use.
// It tries multiple approaches to detect an active listener:
// 1. net.Dial with explicit IPv4 to detect an active connection
// 2. net.Listen to detect if the port is already bound
func CheckPortAvailable(port int) error {
	if port < 1 || port > 65535 {
		return fmt.Errorf("port %d must be between 1 and 65535", port)
	}

	addr := fmt.Sprintf("127.0.0.1:%d", port)

	// Try connecting with explicit IPv4 — if something is actively listening, the dial will succeed
	dialer := net.Dialer{Timeout: time.Second}
	if conn, err := dialer.Dial("tcp4", addr); err == nil {
		conn.Close()
		return fmt.Errorf("port %d is already in use", port)
	}

	// Any dial failure means nothing accepted the connection, so check by binding
	listener, err := net.Listen("tcp4", fmt.Sprintf("0.0.0.0:%d", port))
	if err != nil {
		if errors.Is(err, syscall.EADDRINUSE) {
			return fmt.Errorf("port %d is already in use: %w", port, err)
		}
		return fmt.Errorf("could not check port %d: %w", port, err)
	}
	listener.Close()
	return nil
}
