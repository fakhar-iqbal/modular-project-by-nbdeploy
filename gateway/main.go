package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"syscall"
	"time"
)

// ProxyConfig holds gateway configuration retrieved from environment
type ProxyConfig struct {
	BackendURL    string
	GatewayPort   string
	MLflowTracking string
}

func main() {
	// Configuration from Environment Variables
	config := ProxyConfig{
		BackendURL:    getEnv("BACKEND_URL", "http://localhost:8000"),
		GatewayPort:   getEnv("GATEWAY_PORT", "80"),
		MLflowTracking: getEnv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
	}

	log.Printf("Starting API Gateway. Forwarding to %s, MLflow Tracking: %s", config.BackendURL, config.MLflowTracking)

	// Initialize Reverse Proxy
	target, err := url.Parse(config.BackendURL)
	if err != nil {
		log.Fatalf("Invalid backend URL: %v", err)
	}
	proxy := httputil.NewSingleHostReverseProxy(target)

	// Define Proxy Handler
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Log request for MLflow monitoring simulation (Metadata collection)
		log.Printf("Proxying request: %s %s to %s", r.Method, r.URL.Path, config.BackendURL)

		// Update headers for proper downstream communication
		r.Header.Set("X-Forwarded-Host", r.Header.Get("Host"))
		r.Header.Set("X-MLflow-Tracking-URI", config.MLflowTracking)
		proxy.ServeHTTP(w, r)
	})

	server := &http.Server{
		Addr:         ":" + config.GatewayPort,
		Handler:      handler,
		ReadTimeout:  15 * time.Second,
		WriteTimeout: 15 * time.Second,
	}

	// Graceful Shutdown
	go func() {
		if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("Gateway failed: %v", err)
		}
	}()

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
	<-quit

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := server.Shutdown(ctx); err != nil {
		log.Fatalf("Gateway forced to shutdown: %v", err)
	}

	log.Println("Gateway shut down gracefully")
}

func getEnv(key, fallback string) string {
	if value, ok := os.LookupEnv(key); ok {
		return value
	}
	return fallback
}