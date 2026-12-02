package gateway

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A conversation told to a Claude Code run in words leaves the replies'
// thinking out of the words. Written into the history as the assistant's
// text, earlier thinking reached the model as words in a user message,
// which Anthropic refused as reasoning extraction, and every run started
// anew after the refusal told it again (#6623; solllin on X). The words,
// tool calls and tool results stay. The thinking itself goes on as a
// structured block, with its signature, so a client's thinking reaches
// the model as its own instead of being dropped.
func TestClaudeReplayLeavesThinkingOut(t *testing.T) {
	const secret = "PRIVATE-CHAIN-OF-THOUGHT-6623"
	const sealed = "U0VBTEVELVJFREFDVEVELTY2MjM="
	conv := `[` +
		`{"role":"user","content":"fix the bug"},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"` + secret + ` one","signature":"sig1"},{"type":"redacted_thinking","data":"` + sealed + `"},{"type":"text","text":"reading the file"},{"type":"tool_use","id":"call_1","name":"read","input":{"path":"a.go"}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"package a"}]},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"` + secret + ` two","signature":"sig2"},{"type":"text","text":"fixed it"}]},` +
		`{"role":"user","content":"now add a test"}]`
	fields := `"tools":[{"name":"read","input_schema":{"type":"object"}}],`
	told := func(t *testing.T, blocks []map[string]any) string {
		t.Helper()
		var all strings.Builder
		for _, b := range blocks {
			s, _ := b["text"].(string)
			all.WriteString(s)
			all.WriteString("\n")
		}
		return all.String()
	}
	check := func(t *testing.T, s string, want ...string) {
		t.Helper()
		if strings.Contains(s, secret) || strings.Contains(s, sealed) {
			t.Fatalf("the replay carries the replies' thinking:\n%s", s)
		}
		for _, w := range want {
			if !strings.Contains(s, w) {
				t.Fatalf("the replay lost %q:\n%s", w, s)
			}
		}
	}
	// the thinking goes on as structured blocks, with their signatures,
	// not as words: a block of type thinking carrying sig, and the
	// redacted block carrying the sealed data.
	hasThinking := func(t *testing.T, blocks []map[string]any, sigs ...string) {
		t.Helper()
		got := map[string]bool{}
		for _, b := range blocks {
			if b["type"] == "thinking" {
				if s, _ := b["signature"].(string); s != "" {
					got[s] = true
				}
			}
			if b["type"] == "redacted_thinking" {
				if s, _ := b["data"].(string); s != "" {
					got[s] = true
				}
			}
		}
		for _, sig := range sigs {
			if !got[sig] {
				t.Fatalf("the prompt lost the thinking block %q in %v", sig, blocks)
			}
		}
	}
	// the prompt is a user message, and a thinking block in a user message
	// is a 400 from Anthropic ("thinking blocks may only be in assistant
	// messages"), so the prompt carries no thinking blocks at all: they
	// ride in the run's messages field (claudeHistoryMessages), as
	// assistant content. The words carry none either (#6623).
	noThinking := func(t *testing.T, blocks []map[string]any) {
		t.Helper()
		for _, b := range blocks {
			if b["type"] == "thinking" || b["type"] == "redacted_thinking" {
				t.Fatalf("the prompt kept a thinking block in %v", blocks)
			}
		}
	}
	for _, marks := range []bool{false, true} {
		req := clientCacheRequest(t, fields, conv)
		if !marks {
			req.clientCache = nil
		}
		blocks, err := renderClaudePrompt(req)
		if err != nil {
			t.Fatal(err)
		}
		check(t, told(t, blocks), "fix the bug", "reading the file", "[tool call", "call_1", "package a", "fixed it", "now add a test")
		noThinking(t, blocks)
	}

	// the messages since a reply, told to a run that has the conversation
	// (the -p run's next message, and the interactive run's typed turn)
	req := clientCacheRequest(t, fields, conv)
	turn := renderClaudeTurn(req.Messages[1:], req.Tools)
	check(t, told(t, turn), "reading the file", "[tool call", "package a", "fixed it", "now add a test")
	noThinking(t, turn)

	// the transcript a new interactive run resumes
	dir := t.TempDir()
	long := clientCacheRequest(t, fields, strings.TrimSuffix(conv, "]")+`,{"role":"assistant","content":[{"type":"thinking","thinking":"`+secret+` three","signature":"sig3"},{"type":"text","text":"added"}]},{"role":"user","content":"thanks"}]`)
	if replaySession([]string{dir}, dir, "claude-sonnet-5", long) == nil {
		t.Fatal("no transcript was written")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.jsonl"))
	if len(files) != 1 {
		t.Fatalf("%d transcripts", len(files))
	}
	b, err := os.ReadFile(files[0])
	if err != nil {
		t.Fatal(err)
	}
	// the transcript's words carry no thinking, but its blocks do: parse
	// the user line's content and check the two separately. The reply's
	// own words live in the assistant line after it.
	var user struct {
		Message struct {
			Content []map[string]any `json:"content"`
		} `json:"message"`
	}
	var assistantBlocks []map[string]any
	var words strings.Builder
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		var row struct {
			Type    string `json:"type"`
			Message struct {
				Content any `json:"content"`
			} `json:"message"`
		}
		if json.Unmarshal([]byte(line), &row) != nil {
			continue
		}
		if row.Type == "user" {
			if err := json.Unmarshal([]byte(line), &user); err != nil {
				t.Fatal(err)
			}
			for _, blk := range user.Message.Content {
				if s, _ := blk["text"].(string); s != "" {
					words.WriteString(s)
					words.WriteString("\n")
				}
			}
		}
		if row.Type == "assistant" {
			if s, _ := row.Message.Content.(string); s != "" {
				words.WriteString(s)
				words.WriteString("\n")
			} else if arr, ok := row.Message.Content.([]any); ok {
				for _, blk := range arr {
					if m, ok := blk.(map[string]any); ok {
						assistantBlocks = append(assistantBlocks, m)
						if s, _ := m["text"].(string); s != "" {
							words.WriteString(s)
							words.WriteString("\n")
						}
					}
				}
			}
		}
	}
	check(t, words.String(), "fix the bug", "reading the file", "package a", "fixed it", "now add a test", "added")
	// the user line holds the conversation before the reply, as a user
	// message: it carries no thinking blocks, or Anthropic refuses the
	// resumed run's first message as a 400. The reply's own thinking
	// rides in the assistant line after it, as a thinking block with its
	// signature.
	noThinking(t, user.Message.Content)
	hasThinking(t, assistantBlocks, "sig3")
}
