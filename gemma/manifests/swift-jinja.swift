// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "Jinja", platforms: [.macOS(.v13)], products: [.library(name: "Jinja", targets: ["Jinja"])], dependencies: [.package(path: "../swift-collections")], targets: [.target(name: "Jinja", dependencies: [.product(name: "OrderedCollections", package: "swift-collections")])])
