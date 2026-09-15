// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "swift-huggingface", platforms: [.macOS(.v13)], products: [.library(name: "HuggingFace", targets: ["HuggingFace"])], dependencies: [.package(path: "../eventsource"), .package(path: "../swift-crypto")], targets: [.target(name: "HuggingFace", dependencies: [.product(name: "EventSource", package: "eventsource"), .product(name: "Crypto", package: "swift-crypto")])])
