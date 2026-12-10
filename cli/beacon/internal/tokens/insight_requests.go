package tokens

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/asymptote-labs/agent-beacon/cli/beacon/internal/pricing"
)

// A small reply isn't necessarily an easy task. Require a majority of at least five
// requests, and frame the result as a review prompt, not as a downgrade recommendation.
const smallOutputTokens = 256
const minModelRequests = 5

// Flag overhead only when several requests repeatedly spend at least 1,000 prompt tokens
// on definitions. Do not infer which tools were unnecessary or what their removal would save.
const minToolDefinitionTokens = 1_000
const minToolDefinitionSamples = 3

// Anthropic's documented prompt-cache durations. Without an explicit previous one-hour
// write, a gap must exceed the longer duration to qualify; cache reads can refresh TTL.
const anthropicShortTTL = 5 * time.Minute
const anthropicLongTTL = time.Hour

// InsightSpend is observed coverage, not a savings estimate. Reported and estimated costs
// stay separate so a partial estimate isn't mistaken for a complete bill.
type InsightSpend struct {
	Records          int     `json:"records"`
	ReportedRecords  int     `json:"reported_records"`
	EstimatedRecords int     `json:"estimated_records"`
	ReportedUSD      float64 `json:"reported_usd"`
	EstimatedUSD     float64 `json:"estimated_usd"`
}

type usageSpend struct {
	InsightSpend
	estimated pricing.Microdollars
}

func (s *usageSpend) add(u Usage) {
	s.Records++
	if u.reportedEvents > 0 && u.effectiveReported > 0 && !math.IsInf(s.ReportedUSD+u.effectiveReported, 0) {
		s.ReportedRecords++
		s.ReportedUSD += u.effectiveReported
	} else if u.estimatedEvents > 0 && u.effectiveEstimated <= pricing.Microdollars(math.MaxInt64)-s.estimated {
		s.EstimatedRecords++
		s.estimated += u.effectiveEstimated
	}
}

func (s usageSpend) evidence() InsightSpend {
	s.EstimatedUSD = s.estimated.USD()
	return s.InsightSpend
}

func (s InsightSpend) description() string {
	return fmt.Sprintf("%d usage record(s): $%.6f reported (%d), $%.6f estimated (%d), %d without usable cost.", s.Records, s.ReportedUSD, s.ReportedRecords, s.EstimatedUSD, s.EstimatedRecords, s.Records-s.ReportedRecords-s.EstimatedRecords)
}

type requestGroup struct {
	sessions       map[string]bool
	spend          usageSpend
	switches, idle int
}

func additionalInsights(usage []*usageEvent, pricer *pricing.Pricer) ([]Insight, []InsightCoverage) {
	sessions := map[insightSession][]*usageEvent{}
	type rateRank struct {
		lowest, highest int64
	}
	ranks := map[string]*rateRank{}
	prices := map[string]resolvedModel{}
	modelKey := func(model string) string {
		if _, ok := prices[model]; !ok {
			res, priced := pricer.Lookup(model)
			prices[model] = resolvedModel{res: res, priced: priced}
		}
		if p := prices[model]; p.priced {
			return p.res.Key
		}
		return model
	}
	for _, ue := range usage {
		if ue.contextOnly || ue.cumulative || !requestScoped(ue) || ue.ts.IsZero() {
			continue
		}
		key := insightSessionKey(ue.endpoint, ue.harness, ue.session, ue.run)
		if key.session == "" || key.harness == "" {
			continue
		}
		sessions[key] = append(sessions[key], ue)
		if ue.model == "" {
			continue
		}
		modelKey(ue.model)
		p := prices[ue.model]
		if !p.priced || p.res.Rates.Output <= 0 {
			continue
		}
		r := ranks[key.harness]
		if r == nil {
			r = &rateRank{lowest: p.res.Rates.Output}
			ranks[key.harness] = r
		}
		r.lowest = min(r.lowest, p.res.Rates.Output)
		r.highest = max(r.highest, p.res.Rates.Output)
	}
	cache := map[string]*requestGroup{}
	small := map[string]map[string]bool{}
	type overheadGroup struct {
		sessions       map[string]bool
		measured, high int
	}
	overhead := map[string]*overheadGroup{}
	toolEvaluated := false
	cacheEvaluated, sizeEvaluated := false, false
	for key, es := range sessions {
		less := func(i, j int) bool { return es[i].ts.Before(es[j].ts) }
		if !sort.SliceIsSorted(es, less) {
			sort.SliceStable(es, less)
		}
		highSmall, measured := 0, 0
		toolSamples, highTool := 0, 0
		r := ranks[key.harness]
		for i, ue := range es {
			u := ue.usage
			if n := ue.toolDefinitionTokens; n != nil && *n >= 0 {
				toolSamples++
				if *n >= minToolDefinitionTokens {
					highTool++
				}
			}
			p := prices[ue.model]
			if ue.outputMeasured && u.OutputTokens >= 0 {
				measured++
			}
			if r != nil && r.lowest < r.highest && ue.outputMeasured && u.OutputTokens > 0 && u.OutputTokens <= smallOutputTokens && p.priced && p.res.Rates.Output == r.highest {
				highSmall++
			}
			if i == 0 || !ue.cacheAccounting || u.InputTokens < 0 || u.CacheCreationInputTokens < 0 || u.CacheReadInputTokens < 0 || (u.InputTokens == 0 && u.CacheReadInputTokens == 0 && u.CacheCreationInputTokens == 0) {
				continue
			}
			prev := es[i-1]
			if prev.model == "" || ue.model == "" {
				continue
			}
			gap := ue.ts.Sub(prev.ts)
			if gap <= 0 || (i+1 < len(es) && ue.ts.Equal(es[i+1].ts)) || (i >= 2 && prev.ts.Equal(es[i-2].ts)) {
				continue
			}
			switched := modelKey(prev.model) != modelKey(ue.model)
			ttl := anthropicLongTTL
			// Only use the shorter cutoff when the entire preceding prompt was explicitly written
			// with the default lifetime, with no cached prefix that could have had a longer TTL.
			pu := prev.usage
			if prev.cacheAccounting && prev.cacheTTLMeasured && pu.CacheCreationInputTokens > 0 && pu.CacheCreation1hInputTokens == 0 && pu.CacheReadInputTokens == 0 && pu.InputTokens == 0 {
				ttl = anthropicShortTTL
			}
			idle := !switched && strings.HasPrefix(modelKey(ue.model), "claude-") && key.harness == "claude_code" && gap > ttl
			cacheEvaluated = true
			if (!switched && !idle) || u.CacheReadInputTokens != 0 || u.InputTokens <= 0 {
				continue
			}
			g := cache[key.harness]
			if g == nil {
				g = &requestGroup{sessions: map[string]bool{}}
				cache[key.harness] = g
			}
			if switched {
				g.switches++
			} else {
				g.idle++
			}
			g.sessions[key.session] = true
			g.spend.add(u)
		}
		if toolSamples >= minToolDefinitionSamples {
			toolEvaluated = true
			if highTool >= minToolDefinitionSamples && highTool > toolSamples/2 {
				g := overhead[key.harness]
				if g == nil {
					g = &overheadGroup{sessions: map[string]bool{}}
					overhead[key.harness] = g
				}
				g.sessions[key.session] = true
				g.measured += toolSamples
				g.high += highTool
			}
		}
		if r != nil && r.lowest < r.highest && len(es) >= minModelRequests {
			sizeEvaluated = sizeEvaluated || measured >= minModelRequests
			if measured >= minModelRequests && highSmall > len(es)/2 {
				if small[key.harness] == nil {
					small[key.harness] = map[string]bool{}
				}
				small[key.harness][key.session] = true
			}
		}
	}
	findings := []Insight{}
	for harness, g := range cache {
		spend := g.spend.evidence()
		findings = append(findings, Insight{ID: "cache-miss-after-change:" + harness, Title: "Cache misses after a model change or idle gap", Harness: harness,
			Detail:         fmt.Sprintf("No cache reads on %d request(s) after a model change and %d after an Anthropic idle gap. The sequence does not prove what caused the miss. Total request cost: %s", g.switches, g.idle, spend.description()),
			Recommendation: "Review whether the work needs a model change or can run together with the same prompt prefix.", Sessions: sortedKeys(g.sessions), AffectedRequestSpend: &spend})
	}
	for harness, ss := range small {
		findings = append(findings, Insight{ID: "small-output-high-rate:" + harness, Title: "Small replies on high-output-rate models", Harness: harness,
			Detail:         fmt.Sprintf("In %d session(s), more than half of observed requests had 1–%d output tokens on a model with the highest base output rate among models observed for this agent. Short replies don't show how hard the task was.", len(ss), smallOutputTokens),
			Recommendation: "Review a few of these sessions for repetitive, low-complexity work before changing any model settings.", Sessions: sortedKeys(ss)})
	}
	for harness, g := range overhead {
		findings = append(findings, Insight{ID: "tool-definition-overhead:" + harness, Title: "Repeated tool-definition overhead", Harness: harness,
			Detail:         fmt.Sprintf("%d of %d measured requests in flagged sessions carried at least %d tool-definition tokens. The runtime did not attribute these tokens to individual tools or MCP servers.", g.high, g.measured, minToolDefinitionTokens),
			Recommendation: "Review the enabled tool list and disable unused integrations for tasks that don't need them.", Sessions: sortedKeys(g.sessions)})
	}
	return findings, []InsightCoverage{
		requestRuleCoverage("cache-miss-after-change", "Cache misses after a model change or idle gap", len(cache) > 0, cacheEvaluated, "Need ordered request pairs and explicit cache counters.", "No observed model change or qualifying idle gap was followed by a request with uncached input and zero cache reads."),
		requestRuleCoverage("small-output-high-rate", "Small replies on high-output-rate models", len(small) > 0, sizeEvaluated, "Need at least five requests with output counts in a session and two distinct base output rates for the agent.", "No eligible session had a majority of small replies at the highest observed base output rate."),
		requestRuleCoverage("tool-definition-overhead", "Tool-definition overhead", len(overhead) > 0, toolEvaluated, "Need at least three runtime-reported tool-definition token counts in a session. MCP calls and captured snippets don't measure this overhead.", "No session repeatedly met the tool-definition token threshold."),
	}
}

func requestRuleCoverage(rule, title string, found, evaluated bool, missing, noFinding string) InsightCoverage {
	switch {
	case found:
		return InsightCoverage{Rule: rule, Title: title, Status: InsightFound}
	case !evaluated:
		return InsightCoverage{Rule: rule, Title: title, Status: InsightInsufficientTelemetry, Detail: missing}
	default:
		return InsightCoverage{Rule: rule, Title: title, Status: InsightNotTriggered, Detail: noFinding}
	}
}
