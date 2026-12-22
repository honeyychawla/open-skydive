import Foundation

/// One number of an `ink.draw` "badges" event: `[x, y, "7"]` in frame pixels.
public struct InkMark: Equatable, Sendable {
    public let x: Double
    public let y: Double
    public let text: String

    /// The most numbers drawn at once (src/freefall/numbers.py MAX_NUMBERS).
    public static let limit = 60

    /// `params.items`; anything malformed is left out.
    public static func parse(_ params: JSONValue) -> [InkMark] {
        (params["items"]?.array ?? []).prefix(limit).compactMap { item in
            guard let a = item.array, a.count == 3, case .number(let x) = a[0], case .number(let y) = a[1],
                  x.isFinite, y.isFinite, let text = a[2].string, !text.isEmpty, text.count <= 3 else { return nil }
            return InkMark(x: x, y: y, text: text)
        }
    }
}

/// What Settings offers for Live and for the safety check, and how a choice
/// reaches the brain the app starts. Pure, so it is tested without a UI.
public enum LiveChoices {
    public struct Choice: Equatable, Sendable, Identifiable {
        public let id: String  // the brain's spec, "" = the brain's default
        public let name: String
        public let note: String
        public let keyAccount: String?  // Keychain account it needs
    }

    /// Who you talk to in Live.
    public static let voices: [Choice] = [
        .init(id: "gemini-live:gemini-live-1", name: "Gemini Live",
              note: "One Google model hears you, sees the screen about once a second and acts.",
              keyAccount: "GEMINI_API_KEY"),
        .init(id: "gpt-live:gpt-live-1.2", name: "GPT-Live with your model",
              note: "OpenAI's voice talks with you and can be interrupted. Your model from Settings > Models sees the screen and does the work. "
                + "OpenAI gets your voice and what your model reports back, not the screen.",
              keyAccount: "OPENAI_API_KEY"),
        .init(id: "gemini-duplex:gemini-live-duplex-1", name: "Gemini Live Duplex",
              note: "Like Gemini Live, and it keeps listening while it talks. Billed by the minute.",
              keyAccount: "GEMINI_API_KEY"),
        .init(id: "openai-realtime:gpt-realtime-2.1", name: "OpenAI Realtime",
              note: "One OpenAI model hears you, sees what changes on screen and acts. The most expensive of these.",
              keyAccount: "OPENAI_API_KEY"),
    ]

    public static func voice(_ spec: String) -> Choice? { voices.first { $0.id == spec } }

    /// Who judges whether a step is risky, before Freefall asks you.
    public static let checkers: [Choice] = [
        .init(id: "", name: "Automatic",
              note: "OpenAI Decisions when an OpenAI key is saved, else the check on this Mac.", keyAccount: nil),
        .init(id: "openai:gpt-6-luna", name: "OpenAI Decisions",
              note: "OpenAI gets the step, the request and the newest screen.", keyAccount: "OPENAI_API_KEY"),
        .init(id: "gemini-decision:gemini-decision-2", name: "Gemini Decision",
              note: "Google gets the step, the request and the newest screen.", keyAccount: "GEMINI_API_KEY"),
        .init(id: "local", name: "On this Mac only",
              note: "Fixed rules on your own computer. Nothing is sent.", keyAccount: nil),
    ]

    public static func checker(_ spec: String) -> Choice { checkers.first { $0.id == spec } ?? checkers[0] }

    public static let defaultMaxUSD = 2.0
    public static let defaultIdleMinutes = 10
    public static let maxUSDRange = 0.0...20.0
    public static let idleRange = 0...60

    /// Extra `serve` arguments. Only offered checkers and numbers in range
    /// pass, so a stored value can never inject another flag.
    public static func serveArguments(checker spec: String, maxUSD: Double, idleMinutes: Int) -> [String] {
        var out: [String] = []
        let chosen = checker(spec)
        if !chosen.id.isEmpty { out += ["--decider", chosen.id] }
        let usd = maxUSD.isFinite ? min(maxUSDRange.upperBound, max(maxUSDRange.lowerBound, maxUSD)) : defaultMaxUSD
        let idle = min(idleRange.upperBound, max(idleRange.lowerBound, idleMinutes))
        // Fixed to POSIX: a comma for the decimal point would not parse.
        out += ["--live-max-usd", String(format: "%.2f", locale: Locale(identifier: "en_US_POSIX"), usd)]
        out += ["--live-idle-off-min", String(idle)]
        return out
    }

    /// The line under the Live switch: the model, what it sees, what it costs.
    public static func detail(_ s: LiveState) -> String? {
        if let e = s.error { return e }
        guard let provider = s.provider else { return nil }
        let model = provider.split(separator: ":").last.map(String.init) ?? provider
        var parts = [model]
        if let fps = s.fps, fps <= 0 {
            parts.append("voice only")
        } else {
            parts.append("\(max(1, Int((s.fps ?? 1).rounded()))) fps")
        }
        if let cost = s.cost_usd {
            parts.append(cost < 0.01 ? "under $0.01"
                         : "$" + String(format: "%.2f", locale: Locale(identifier: "en_US_POSIX"), cost))
        }
        if let m = s.minutes, m >= 1 { parts.append("\(Int(m)) min") }
        return parts.joined(separator: " · ")
    }

    /// Why a choice cannot work yet, or nil.
    public static func missingKeyNote(_ choice: Choice, hasKey: (String) -> Bool) -> String? {
        guard let account = choice.keyAccount, !hasKey(account) else { return nil }
        let key = account.hasPrefix("GEMINI") ? "a Gemini" : "an OpenAI"
        return "Needs \(key) key: paste it in Settings > Models."
    }
}
