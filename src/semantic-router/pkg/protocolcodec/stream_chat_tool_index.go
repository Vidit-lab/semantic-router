package protocolcodec

import "encoding/json"

// chatToolIndexAssigner gives a position to each streamed tool call that
// omits "index". Gemini's OpenAI-compatible API streams every call of a
// parallel turn whole, one call per chunk, without an index. Decoded as is,
// each call lands on position 0, and the second call reads as the first one
// changing its ID. A call without an index continues the call that carries
// its ID; one with a new ID takes the next free position; one with neither
// continues the latest call, as an index-less fragment can only extend it.
type chatToolIndexAssigner struct {
	byID   map[string]int
	next   int
	latest int
}

func (assigner *chatToolIndexAssigner) assign(data []byte, choices []chatChunkChoiceWire) {
	if !chatChunkHasToolCalls(choices) {
		return
	}
	var probe struct {
		Choices []struct {
			Delta struct {
				ToolCalls []struct {
					Index *int `json:"index"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &probe) != nil || len(probe.Choices) != len(choices) {
		return
	}
	for choiceIndex := range choices {
		calls := choices[choiceIndex].Delta.ToolCalls
		probed := probe.Choices[choiceIndex].Delta.ToolCalls
		if len(probed) != len(calls) {
			continue
		}
		for callIndex := range calls {
			call := &calls[callIndex]
			if probed[callIndex].Index == nil {
				call.Index = assigner.position(call.ID)
			}
			assigner.observe(call.ID, call.Index)
		}
	}
}

func (assigner *chatToolIndexAssigner) position(id string) int {
	if id == "" {
		return assigner.latest
	}
	if index, found := assigner.byID[id]; found {
		return index
	}
	return assigner.next
}

func (assigner *chatToolIndexAssigner) observe(id string, index int) {
	if index < 0 {
		return
	}
	if id != "" {
		if assigner.byID == nil {
			assigner.byID = make(map[string]int)
		}
		if _, found := assigner.byID[id]; !found {
			assigner.byID[id] = index
		}
	}
	assigner.latest = index
	assigner.next = max(assigner.next, index+1)
}

func chatChunkHasToolCalls(choices []chatChunkChoiceWire) bool {
	for _, choice := range choices {
		if len(choice.Delta.ToolCalls) > 0 {
			return true
		}
	}
	return false
}
