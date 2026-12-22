import Foundation
import Testing
@testable import FreefallCore

/// Settings > Voice > Live and Settings > Models > Safety check.
@Suite struct LiveChoicesTests {
    @Test func everyOfferedVoiceMayBeStartedAndNamesItsCompanyAndKey() {
        for v in LiveChoices.voices {
            #expect(LiveProviders.forApp(v.id) == v.id)
            let company = v.keyAccount == "GEMINI_API_KEY" ? "Google" : "OpenAI"
            #expect(Disclosure.recipients(provider: "Anthropic", liveProvider: v.id, openAIKey: false) == ["Anthropic", company])
            #expect(BrainLaunch.brainKeyAccounts(provider: "Anthropic", liveProvider: v.id).contains(v.keyAccount!))
        }
        #expect(LiveChoices.voices.first?.id == LiveProviders.appDefault)
    }

    @Test func aPickedCheckerBringsItsKeyAndIsNamed() {
        let keys = BrainLaunch.brainKeyAccounts(provider: "Anthropic", liveProvider: "gpt-live:gpt-live-1.2",
                                                checker: "gemini-decision:gemini-decision-2")
        #expect(keys == ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"])
        #expect(Disclosure.recipients(provider: "Anthropic", liveProvider: nil, openAIKey: false,
                                      decider: "gemini-decision:gemini-decision-2") == ["Anthropic", "Google"])
        #expect(!BrainLaunch.brainKeyAccounts(provider: "Anthropic", liveProvider: "gpt-live:x").contains("GEMINI_API_KEY"))
    }

    @Test func onlyOfferedCheckersAndNumbersInRangeReachTheCommandLine() {
        #expect(LiveChoices.serveArguments(checker: "", maxUSD: 2, idleMinutes: 10)
            == ["--live-max-usd", "2.00", "--live-idle-off-min", "10"])
        #expect(LiveChoices.serveArguments(checker: "gemini-decision:gemini-decision-2", maxUSD: 0.5, idleMinutes: 0)
            == ["--decider", "gemini-decision:gemini-decision-2", "--live-max-usd", "0.50", "--live-idle-off-min", "0"])
        // A stored value from somewhere else never becomes a flag.
        let odd = LiveChoices.serveArguments(checker: "--config /tmp/x", maxUSD: .nan, idleMinutes: -5)
        #expect(odd == ["--live-max-usd", "2.00", "--live-idle-off-min", "0"])
        #expect(LiveChoices.serveArguments(checker: "", maxUSD: 1e9, idleMinutes: 9999)
            == ["--live-max-usd", "20.00", "--live-idle-off-min", "60"])
    }

    @Test func theLineUnderTheSwitchSaysWhatItSeesAndCosts() {
        #expect(LiveChoices.detail(LiveState(on: true, provider: "gemini-live:gemini-live-1", fps: 1)) == "gemini-live-1 · 1 fps")
        #expect(LiveChoices.detail(LiveState(on: true, provider: "openai-realtime:gpt-realtime-2.1", fps: 0.5))
            == "gpt-realtime-2.1 · 1 fps")
        #expect(LiveChoices.detail(LiveState(on: true, provider: "gpt-live:gpt-live-1.2", fps: 0, costUSD: 0.1234, minutes: 2.6))
            == "gpt-live-1.2 · voice only · $0.12 · 2 min")
        #expect(LiveChoices.detail(LiveState(on: true, provider: "gpt-live:gpt-live-1.2", fps: 0, costUSD: 0.001, minutes: 0))
            == "gpt-live-1.2 · voice only · under $0.01")
        #expect(LiveChoices.detail(LiveState(on: false, provider: "x:y", error: "Live stopped")) == "Live stopped")
        #expect(LiveChoices.detail(LiveState(on: false)) == nil)
    }

    @Test func aMissingKeyIsSaidInPlainWords() {
        let gpt = LiveChoices.voice("gpt-live:gpt-live-1.2")!
        #expect(LiveChoices.missingKeyNote(gpt, hasKey: { _ in false }) == "Needs an OpenAI key: paste it in Settings > Models.")
        #expect(LiveChoices.missingKeyNote(gpt, hasKey: { $0 == "OPENAI_API_KEY" }) == nil)
        #expect(LiveChoices.missingKeyNote(LiveChoices.checker("local"), hasKey: { _ in false }) == nil)
    }

    @Test func costArrivesFromTheBrain() throws {
        let env = try Envelope.decode(
            #"{"type":"live.state","id":"e1","ts":1,"data":{"on":true,"provider":"gpt-live:gpt-live-1.2","fps":0,"audio_rate":24000,"cost_usd":0.25,"minutes":5}}"#)
        let s = try env.payload(LiveState.self)
        #expect(s.cost_usd == 0.25 && s.minutes == 5 && s.fps == 0)
    }

    @Test func numbersOnScreenAreReadAndAnythingMalformedIsLeftOut() throws {
        let env = try Envelope.decode(
            #"{"type":"ink.draw","id":"e1","ts":1,"data":{"shape":"badges","ttl_ms":45000,"params":{"items":[[20,102,"1"],[300,104,"2"],[1,2],["a",2,"3"],[1,2,""],[1,2,"12345"],7]}}}"#)
        let ink = try env.payload(InkDraw.self)
        #expect(ink.shape == "badges")
        #expect(InkMark.parse(ink.params) == [InkMark(x: 20, y: 102, text: "1"), InkMark(x: 300, y: 104, text: "2")])
        let none = try JSONDecoder().decode(JSONValue.self, from: Data(#"{"items":[]}"#.utf8))
        #expect(InkMark.parse(none).isEmpty)
        let many = JSONValue.object(["items": .array(Array(repeating: .array([.number(1), .number(2), .string("1")]), count: 500))])
        #expect(InkMark.parse(many).count == InkMark.limit)
    }
}
