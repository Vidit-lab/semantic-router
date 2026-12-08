package protocolcodec

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Gemini OpenAI-compatible live conformance receipt, observed 2026-12-08 on
// POST https://generativelanguage.googleapis.com/v1beta/openai/chat/completions.
// Each testdata/providers/gemini-openai-compat-* file is one reply byte for
// byte, and its size is pinned here so an edited capture cannot pass as
// conformance.
//
//   - parallel-tool-calls-stream: "model":"gemini-2.5-flash", one function
//     tool get_weather(city), "What is the weather in Paris and in Tokyo? Call
//     the tool once for each city, in parallel.", "stream":true and
//     "stream_options":{"include_usage":true};
//   - unknown-model-error: "model":"gemini-does-not-exist-9" (HTTP 404);
//   - invalid-api-key-error: an invalid API key (HTTP 400);
//   - quota-error: a free-tier key over its input tokens per minute (HTTP 429).
//
// Gemini streams each call of a parallel turn whole, one call per chunk, with
// no "index", and ends the turn with finish_reason "stop". Its errors are
// google.rpc.Status objects (an integer code, a message and a status name,
// no type) wrapped in a one-element JSON array.
const geminiCapturePrefix = "gemini-openai-compat-"

var geminiCaptureBytes = map[string]int{
	"chat-parallel-tool-calls-stream.sse": 1314,
	"chat-unknown-model-error-out.json":   287,
	"chat-invalid-api-key-error-out.json": 119,
	"chat-quota-error-out.json":           1678,
}

func geminiCapture(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", "providers", geminiCapturePrefix+name))
	if err != nil {
		t.Fatalf("no provider conformance capture %s: %v", name, err)
	}
	if want, pinned := geminiCaptureBytes[name]; !pinned || len(body) != want {
		t.Fatalf("%s = %d bytes, want the observed %d", name, len(body), want)
	}
	return body
}

func TestGeminiParallelToolCallStreamKeepsEveryCall(t *testing.T) {
	capture := geminiCapture(t, "chat-parallel-tool-calls-stream.sse")
	wants := map[llmprotocol.WireFormat][]string{
		llmprotocol.OpenAIChatV1: {
			`"index":0,"id":"call_5051723961708335007"`, `"index":1,"id":"call_5051723961708331786"`,
		},
		llmprotocol.OpenAIResponsesV1: {
			`"call_id":"call_5051723961708335007"`, `"output_index":1`, `"call_id":"call_5051723961708331786"`,
			`"type":"response.completed"`,
		},
		llmprotocol.AnthropicMessagesV1: {
			`"index":0,"content_block":{"id":"toolu_`, `"index":1,"content_block":{"id":"toolu_`,
			`"stop_reason":"tool_use"`,
		},
	}
	for target, want := range wants {
		for _, split := range []bool{false, true} {
			stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, target, llmprotocol.StreamContext{
				Context: context.Background(), PublicModel: "routed",
			})
			if err != nil {
				t.Fatal(err)
			}
			reads := [][]byte{capture}
			if split {
				reads = bytes.SplitAfter(capture, []byte("\n\n"))
			}
			var out bytes.Buffer
			for _, read := range reads {
				frames, _, _, pushErr := stream.Push(read)
				out.Write(bytes.Join(frames, nil))
				if pushErr != nil {
					t.Fatalf("%s split=%v: Push() error = %v\n%s", target, split, pushErr, out.String())
				}
			}
			frames, _, _, endErr := stream.Finalize(nil)
			out.Write(bytes.Join(frames, nil))
			if endErr != nil {
				t.Fatalf("%s split=%v: Finalize() error = %v", target, split, endErr)
			}
			if missing := ollamaInOrder(out.String(), want); missing != "" {
				t.Fatalf("%s split=%v: output lacks %s in order:\n%s", target, split, missing, out.String())
			}
			for _, city := range []string{"Paris", "Tokyo"} {
				if !strings.Contains(out.String(), city) {
					t.Fatalf("%s split=%v: output lost the %s call:\n%s", target, split, city, out.String())
				}
			}
		}
	}
}

func TestChatToolIndexAssignerOnlyFillsMissingIndexes(t *testing.T) {
	chunk := func(calls string) string {
		return `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[` +
			calls + `]},"finish_reason":null}]}` + "\n\n"
	}
	finish := `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n"
	cases := []struct {
		name string
		body string
		want []string
	}{
		{
			name: "an index-less fragment continues the latest call",
			body: chunk(`{"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`) +
				chunk(`{"function":{"arguments":"1}"}}`) +
				chunk(`{"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}`) + finish,
			want: []string{`"index":0,"id":"call_a"`, `"arguments":"1}"`, `"index":1,"id":"call_b"`},
		},
		{
			name: "a repeated ID rejoins its call",
			body: chunk(`{"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`) +
				chunk(`{"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}`) +
				chunk(`{"id":"call_a","function":{"arguments":"1}"}}`) + finish,
			want: []string{`"index":0,"id":"call_a"`, `"index":1,"id":"call_b"`, `"index":0,"function":{"arguments":"1}"}`},
		},
		{
			name: "explicit indexes are kept and later index-less calls follow them",
			body: chunk(`{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"}},{"index":1,"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}`) +
				chunk(`{"id":"call_c","type":"function","function":{"name":"h","arguments":"{}"}}`) + finish,
			want: []string{`"index":0,"id":"call_a"`, `"index":1,"id":"call_b"`, `"index":2,"id":"call_c"`},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
				Context: context.Background(), PublicModel: "routed",
			})
			if err != nil {
				t.Fatal(err)
			}
			frames, _, _, pushErr := stream.Push([]byte(tc.body))
			if pushErr != nil {
				t.Fatalf("Push() error = %v", pushErr)
			}
			end, _, _, endErr := stream.Finalize(nil)
			if endErr != nil {
				t.Fatalf("Finalize() error = %v", endErr)
			}
			out := string(bytes.Join(append(frames, end...), nil))
			if missing := ollamaInOrder(out, tc.want); missing != "" {
				t.Fatalf("output lacks %s in order:\n%s", missing, out)
			}
		})
	}
}

func TestGeminiTransportErrorsKeepTheProviderMessage(t *testing.T) {
	cases := []struct {
		name     string
		category llmprotocol.ErrorCategory
		code     string
		message  string
		absent   string
	}{
		{name: "chat-invalid-api-key-error-out.json", category: llmprotocol.ErrorInvalidRequest, code: "400", message: "Please pass a valid API key"},
		{name: "chat-unknown-model-error-out.json", category: llmprotocol.ErrorNotFound, code: "404", message: "models/gemini-does-not-exist-9 is not found"},
		{
			name: "chat-quota-error-out.json", category: llmprotocol.ErrorRateLimited, code: "429", message: "Please retry in 32.624737764s.",
			// The typed details name quota identifiers; they stay at the edge.
			absent: "GenerateContentInputTokensPerModelPerMinute",
		},
	}
	engine := NewBuiltinEngine()
	for _, tc := range cases {
		body := geminiCapture(t, tc.name)
		for _, source := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
				result, err := engine.TranslateTransportError(source, target, body, nil)
				if err != nil {
					t.Fatalf("%s %s->%s: TranslateTransportError() error = %v", tc.name, source, target, err)
				}
				got := result.TransportError.Error
				if got == nil || got.Category != tc.category || got.Code != tc.code || !strings.Contains(got.Message, tc.message) {
					t.Fatalf("%s %s->%s: error = %+v", tc.name, source, target, got)
				}
				if !strings.Contains(string(result.Body), tc.message) {
					t.Fatalf("%s %s->%s: body lost the provider message: %s", tc.name, source, target, result.Body)
				}
				if tc.absent != "" && strings.Contains(string(result.Body), tc.absent) {
					t.Fatalf("%s %s->%s: body forwarded the error details: %s", tc.name, source, target, result.Body)
				}
			}
		}
	}
}

func TestGoogleErrorShapeDoesNotCaptureOtherBodies(t *testing.T) {
	for _, body := range []string{
		`[]`,
		`[{"error":{"code":400,"message":"a","status":"INVALID_ARGUMENT"}},{"error":{"code":400,"message":"b","status":"INVALID_ARGUMENT"}}]`,
		`{"error":{"type":"invalid_request_error","message":"m","status":"INVALID_ARGUMENT"}}`,
		`{"error":{"code":400,"message":"no status"}}`,
	} {
		if _, google := googleTransportErrorObject([]byte(body)); google {
			t.Fatalf("googleTransportErrorObject(%s) = true", body)
		}
	}
	// The bare object, as the native Gemini API sends it, is read too.
	if _, google := googleTransportErrorObject([]byte(`{"error":{"code":400,"message":"m","status":"INVALID_ARGUMENT"}}`)); !google {
		t.Fatal("bare google.rpc.Status error object was not recognized")
	}
}
