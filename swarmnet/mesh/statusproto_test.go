package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestSignedStatusRoundTripAndTamper(t *testing.T) {
	key := newKey()
	coord := testNode(t, key, "http://127.0.0.1:8470")
	coord.h.SetStreamHandler(statusProto, coord.handleStatus)
	pc := testNode(t, key, "")
	connect(t, pc, coord)
	report := []byte(`{"kind":"public_status","nodes_online":3,"inference_nodes":1,"training_nodes":0,"graphify_satellites":0,"pooled_gpu":{"vram_total_gb":20,"vram_used_gb":5},"serving":true}`)
	env, err := coord.signStatusReport(report)
	if err != nil {
		t.Fatal(err)
	}
	got, err := pc.fetchStatus(context.Background(), coord.h.ID())
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(env) {
		t.Fatalf("fetched envelope differs")
	}
	if _, err := verifyStatusEnvelope(env, time.Now()); err != nil {
		t.Fatal(err)
	}
	tampered := strings.Replace(string(env), `"nodes_online":3`, `"nodes_online":99`, 1)
	if _, err := verifyStatusEnvelope([]byte(tampered), time.Now()); err == nil {
		t.Fatal("tampered status must be refused")
	}
	var decoded statusEnvelope
	if err := json.Unmarshal(env, &decoded); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyStatusEnvelope(env, time.Unix(decoded.ExpiresAt+1, 0)); err == nil {
		t.Fatal("expired status must be refused")
	}
}

func TestSignedStatusRejectsBadReport(t *testing.T) {
	coord := testNode(t, newKey(), "http://127.0.0.1:8470")
	if _, err := coord.signStatusReport([]byte(`{"kind":"other"}`)); err == nil {
		t.Fatal("non-public status must be refused")
	}
}
