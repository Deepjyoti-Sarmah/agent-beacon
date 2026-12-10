package tokens

import (
	"strings"
	"testing"
	"time"

	"github.com/asymptote-labs/agent-beacon/cli/beacon/internal/endpoint/schema"
)

func TestRequestInsightsEvidenceAndNearMisses(t *testing.T) {
	start := time.Date(2026, 6, 11, 10, 0, 0, 0, time.UTC)
	var events []schema.Event
	add := func(minutes int, session, model string, input, read, output int64, tools *int64, cacheMeasured bool) {
		events = append(events, usageEventFixture(start.Add(time.Duration(minutes)*time.Minute).Format(time.RFC3339), "claude_code", session, model, func(e *schema.Event) {
			e.Message = "claude_code.api_request"
			u := &schema.GenAIUsageInfo{InputTokens: int64Ptr(input), OutputTokens: int64Ptr(output), CostUSD: floatPtr(.02)}
			if cacheMeasured {
				u.CacheRead = &schema.GenAIUsageCacheReadInfo{InputTokens: int64Ptr(read)}
				u.CacheCreation = &schema.GenAIUsageCacheCreationInfo{InputTokens: int64Ptr(0)}
			}
			e.GenAI = &schema.GenAIInfo{Usage: u, Request: &schema.GenAIRequestInfo{ToolDefinitionTokens: tools}}
		}))
	}
	sonnet, opus := "claude-sonnet-4-5", "claude-opus-4-5"
	add(0, "hits", sonnet, 1000, 0, 100, nil, true)
	add(1, "hits", opus, 1000, 0, 100, int64Ptr(1000), true) // model switch with no reads
	add(2, "hits", opus, 1000, 0, 100, int64Ptr(1001), true)
	add(62, "hits", opus, 1000, 0, 100, int64Ptr(999), true)   // exactly 1h, not beyond
	add(123, "hits", opus, 1000, 0, 100, int64Ptr(1500), true) // >1h with no reads
	add(184, "hits", opus, 1000, 200, 100, nil, true)          // long idle but cache hit
	add(185, "hits", sonnet, 1000, 0, 100, nil, false)         // unknown counters, not a miss
	add(1, "near-miss", opus, 1000, 0, 257, int64Ptr(999), true)
	add(2, "near-miss", opus, 1000, 0, 257, int64Ptr(1000), true)
	add(3, "near-miss", opus, 1000, 0, 257, int64Ptr(0), true)
	r := Aggregate(events, Options{IncludeInsights: true})
	findings := map[string]Insight{}
	for _, f := range *r.Insights {
		findings[strings.SplitN(f.ID, ":", 2)[0]] = f
	}
	for _, name := range []string{"cache-miss-after-change", "small-output-high-rate", "tool-definition-overhead"} {
		f := findings[name]
		if len(f.Sessions) != 1 || f.Sessions[0] != "hits" {
			t.Fatalf("%s: %+v", name, f)
		}
	}
	cache := findings["cache-miss-after-change"]
	if s := cache.AffectedRequestSpend; s == nil || s.Records != 2 || s.ReportedRecords != 2 || s.ReportedUSD != .04 || cache.ImpactUSD != nil {
		t.Fatalf("cache: %+v; spend: %+v", cache, s)
	}
}

func TestRequestInsightsShortCacheTTLRequiresReportedBreakdown(t *testing.T) {
	for _, tc := range []struct {
		name       string
		hourTokens *int64
		want       bool
	}{
		{"explicit short write", int64Ptr(0), true},
		{"unknown breakdown", nil, false},
		{"mixed lifetime", int64Ptr(1), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fixture := func(at string, input, write int64, hour *int64) schema.Event {
				return usageEventFixture(at, "claude_code", "ttl", "claude-sonnet-4-5", func(e *schema.Event) {
					e.Message = "claude_code.api_request"
					e.GenAI = &schema.GenAIInfo{Usage: &schema.GenAIUsageInfo{
						InputTokens:   int64Ptr(input),
						CacheRead:     &schema.GenAIUsageCacheReadInfo{InputTokens: int64Ptr(0)},
						CacheCreation: &schema.GenAIUsageCacheCreationInfo{InputTokens: int64Ptr(write), Ephemeral1hInputTokens: hour},
					}}
				})
			}
			r := Aggregate([]schema.Event{fixture("2026-06-11T10:00:00Z", 0, 1000, tc.hourTokens), fixture("2026-06-11T10:06:00Z", 1000, 0, nil)}, Options{IncludeInsights: true})
			found := false
			for _, f := range *r.Insights {
				found = found || strings.HasPrefix(f.ID, "cache-miss-after-change:")
			}
			if found != tc.want {
				t.Fatalf("found = %t; want %t", found, tc.want)
			}
		})
	}
}

func TestTokenInsightsSpendStrictlyAfterPressureInWindow(t *testing.T) {
	fixture := func(minute, session string, used *int64, cost *float64) schema.Event {
		return usageEventFixture("2026-06-11T10:"+minute+":00Z", "claude_code", session, "claude-sonnet-4-5", func(e *schema.Event) {
			e.GenAI = &schema.GenAIInfo{Usage: &schema.GenAIUsageInfo{InputTokens: int64Ptr(10), CostUSD: cost}, Context: &schema.GenAIContextInfo{UsedTokens: used, LimitTokens: int64Ptr(100)}}
		})
	}
	events := []schema.Event{fixture("00", "focus", nil, floatPtr(.01)), fixture("01", "focus", int64Ptr(90), floatPtr(.01)), fixture("01", "focus", nil, floatPtr(.01)), fixture("02", "focus", nil, floatPtr(.02)), fixture("03", "focus", nil, nil), fixture("04", "focus", nil, floatPtr(.04)), fixture("03", "other", nil, floatPtr(.05))}
	until := time.Date(2026, 6, 11, 10, 3, 0, 0, time.UTC)
	r := Aggregate(events, Options{IncludeInsights: true, Until: until})
	for _, f := range *r.Insights {
		if !strings.HasPrefix(f.ID, "context-pressure:") {
			continue
		}
		s := f.PostPressure
		if s == nil || s.Records != 2 || s.ReportedRecords != 1 || s.ReportedUSD != .02 || s.EstimatedRecords != 0 || s.EstimatedUSD != 0 {
			t.Fatalf("spend: %+v", s)
		}
		return
	}
	t.Fatal("missing pressure finding")
}

func floatPtr(n float64) *float64 { return &n }
