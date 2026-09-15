// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "TurboFieldfare", platforms: [.macOS(.v26)], products: [
.executable(name: "TurboFieldfareRepack", targets: ["TurboFieldfareRepack"]),
.executable(name: "TurboFieldfareCLI", targets: ["TurboFieldfareCLI"])],
dependencies: [.package(path: "Dependencies/swift-transformers")], targets: [
.target(name: "TurboFieldfareFormat", path: "Sources/TurboFieldfareFormat"),
.target(name: "TurboFieldfareRepackCore", dependencies: ["TurboFieldfareFormat"], path: "Sources/TurboFieldfareRepack/Core"),
.executableTarget(name: "TurboFieldfareRepack", dependencies: ["TurboFieldfareRepackCore"], path: "Sources/TurboFieldfareRepack/Command"),
.target(name: "TurboFieldfare", dependencies: ["TurboFieldfareFormat", .product(name: "Tokenizers", package: "swift-transformers"), .product(name: "Hub", package: "swift-transformers")], path: "Sources/TurboFieldfare", resources: [.copy("Metal")]),
.target(name: "TurboFieldfareCLICore", dependencies: ["TurboFieldfare"], path: "Sources/TurboFieldfareCLI", exclude: ["Command"]),
.executableTarget(name: "TurboFieldfareCLI", dependencies: ["TurboFieldfareCLICore"], path: "Sources/TurboFieldfareCLI/Command"),
.target(name: "TurboFieldfareValidationSupport", dependencies: ["TurboFieldfare"], path: "Sources/TurboFieldfareValidation/Support"),
.testTarget(name: "TurboFieldfareTestsCore", dependencies: ["TurboFieldfare", "TurboFieldfareValidationSupport", "TurboFieldfareRepackCore", "TurboFieldfareCLICore", .product(name: "Hub", package: "swift-transformers")], path: "Tests/TurboFieldfare/Core", resources: [.copy("Runtime/Vision/Fixtures/images")])])
