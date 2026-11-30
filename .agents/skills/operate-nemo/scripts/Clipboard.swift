// Hold all pasteboard representations in RAM while the acoustic fixture runs.
import AppKit
import Foundation

let board = NSPasteboard.general
let initial = board.changeCount
var owned = initial
var saved = [NSPasteboardItem]()
for item in board.pasteboardItems ?? [] {
    let copy = NSPasteboardItem()
    for type in item.types {
        guard let data = item.data(forType: type), copy.setData(data, forType: type) else { exit(2) }
    }
    saved.append(copy)
}
guard board.changeCount == initial else { exit(2) }
let phrase = CommandLine.arguments[1]
func words(_ s: String) -> [Substring] { s.lowercased().split { !$0.isLetter } }
func reply(_ s: String) { print(s); fflush(stdout) }
var reference: String?
let sentinel = UUID().uuidString
reply("ready")
while let command = readLine() {
    let fields = command.split(separator: " ")
    switch fields.first {
    case "claim":
        let count = board.changeCount
        guard let text = board.string(forType: .string), words(text) == words(phrase),
              count != initial, count == board.changeCount else { reply("mismatch"); continue }
        guard fields.count == 1 || (fields.count == 2 && Int(fields[1]) == count) else {
            reply("clipboard changed after insertion"); continue
        }
        owned = count
        reference = text
        reply("fixture matched")
    case "replace":
        guard reference != nil, board.changeCount == owned else { reply("unrelated clipboard"); continue }
        board.clearContents()
        guard board.setString(sentinel, forType: .string) else { reply("write failed"); continue }
        owned = board.changeCount
        reply("sentinel written")
    case "compare":
        let count = board.changeCount
        guard let reference, count != owned, board.string(forType: .string) == reference,
              count == board.changeCount else { reply("mismatch"); continue }
        owned = count
        reply("exact recall matched")
    default: break
    }
}
if board.changeCount != owned {
    // A failed run may still have delivered our known fixture.
    let count = board.changeCount
    guard let text = board.string(forType: .string), words(text) == words(phrase),
          count == board.changeCount else { exit(3) }
    owned = count
}
if owned != initial {
    guard board.changeCount == owned else { exit(3) }
    board.clearContents()
    guard saved.isEmpty || board.writeObjects(saved) else { exit(4) }
}
