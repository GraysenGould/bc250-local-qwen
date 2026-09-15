// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "swift-transformers", platforms: [.macOS(.v13)], products: [.library(name: "Hub", targets: ["Hub"]), .library(name: "Tokenizers", targets: ["Tokenizers"])], dependencies: [.package(path: "../swift-jinja"), .package(path: "../swift-huggingface"), .package(path: "../swift-collections"), .package(path: "../swift-crypto"), .package(path: "../yyjson")], targets: [
.target(name: "Hub", dependencies: [.product(name: "Jinja", package: "swift-jinja"), .product(name: "HuggingFace", package: "swift-huggingface"), .product(name: "OrderedCollections", package: "swift-collections"), .product(name: "Crypto", package: "swift-crypto"), .product(name: "yyjson", package: "yyjson")], resources: [.process("Resources")], swiftSettings: [.enableExperimentalFeature("StrictConcurrency")]),
.target(name: "Tokenizers", dependencies: ["Hub", .product(name: "Jinja", package: "swift-jinja")])])
