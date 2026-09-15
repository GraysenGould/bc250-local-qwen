// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "EventSource", platforms: [.macOS(.v12)], products: [.library(name: "EventSource", targets: ["EventSource"])], targets: [.target(name: "EventSource")])
