// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "swift-crypto", products: [.library(name: "Crypto", targets: ["Crypto"])], targets: [.target(name: "Crypto", exclude: ["CMakeLists.txt", "AEADs/Nonces.swift.gyb", "Digests/Digests.swift.gyb", "Key Agreement/ECDH.swift.gyb", "Signatures/ECDSA.swift.gyb", "Signatures/MLDSA.swift.gyb", "Signatures/BoringSSL/MLDSA_boring.swift.gyb", "KEM/MLKEM.swift.gyb", "KEM/BoringSSL/MLKEM_boring.swift.gyb"], resources: [.copy("PrivacyInfo.xcprivacy")], swiftSettings: [.define("CRYPTO_IN_SWIFTPM")])])
