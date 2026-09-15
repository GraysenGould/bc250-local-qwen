// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "GemmaInstaller", platforms: [.macOS(.v26)], targets: [
.target(name: "TurboFieldfareFormat", path: "Sources/TurboFieldfareFormat"),
.target(name: "TurboFieldfareRepackCore", dependencies: ["TurboFieldfareFormat"], path: "Sources/TurboFieldfareRepack/Core"),
.executableTarget(name: "TurboFieldfareRepack", dependencies: ["TurboFieldfareRepackCore"], path: "Sources/TurboFieldfareRepack/Command")])
