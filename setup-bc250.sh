#!/bin/bash
# Fedora userspace toolchain; no system package installation or sudo required.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .runtime/packages .runtime/toolchain models
if [ ! -d .runtime/llama.cpp/.git ]; then
    git clone https://github.com/ggml-org/llama.cpp.git .runtime/llama.cpp
    git -C .runtime/llama.cpp checkout 7cf1c54a96d4e950ffa614b94babf762803a8de7
    git -C .runtime/llama.cpp apply "$PWD/patches/llama-bc250-lossy.patch" "$PWD/patches/llama-bc250-vulkan-columns.patch"
fi
# Vulkan loader/development libraries are already installed on this BC-250.
dnf download --repo=fedora --repo=updates --arch=x86_64 --destdir .runtime/packages \
    gcc-c++ libstdc++-devel glslc ninja-build cmake rhash jsoncpp
dnf download --repo=fedora --repo=updates --arch=noarch --destdir .runtime/packages \
    cmake-data spirv-headers-devel
for pkg in .runtime/packages/*.x86_64.rpm .runtime/packages/*.noarch.rpm; do
    rpm2cpio "$pkg" | (cd .runtime/toolchain && cpio -idmu --quiet)
done
cat > .runtime/cxx <<'CXX'
#!/bin/bash
root="$(cd "$(dirname "$0")/toolchain/usr" && pwd)"
exec "$root/bin/g++" -B"$root/libexec/gcc/x86_64-redhat-linux/16/" \
    -B/usr/libexec/gcc/x86_64-redhat-linux/16/ -B/usr/lib/gcc/x86_64-redhat-linux/16/ \
    -isystem "$root/include" -isystem "$root/include/c++/16" \
    -isystem "$root/include/c++/16/x86_64-redhat-linux" -isystem "$root/include/c++/16/backward" \
    -L"$root/lib64" "$@"
CXX
chmod +x .runtime/cxx
ln -sf /usr/lib64/libstdc++.so.6 .runtime/toolchain/usr/lib64/libstdc++.so
./build-bc250.sh
podman pull docker.io/library/python@sha256:2fe5997d249a808b8eeea52c58a1dbffbba28754dc11699ef5c029f2d818ce79
