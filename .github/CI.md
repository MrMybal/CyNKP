# Continuous integration

The build workflow is manually dispatched with a **published CyNNL 0.3+ ref**. The CyNNL `main` branch currently provides 0.2, while this CyNKP snapshot requires the local 0.3 implementation. Automatic push/pull-request builds can be enabled after that dependency is published and a compatible ref is pinned.

The dispatch runs CPU tests on Windows/Linux and a Vulkan/Slang configuration on Mesa Lavapipe. Supply the branch, tag or full commit in `cynnl_ref`. If CyNNL is private, configure `CYNNL_READ_TOKEN` as a repository secret with read-only access to that dependency; the automatic token is scoped to the current repository. Never put a credential in the workflow or documentation.

To validate before a dependency release, use the local CMake/CTest commands in the project README with `CYNNL_DIR` pointing to CyNNL 0.3. GPU backend support and performance depend on the device; Lavapipe does not establish hardware cooperative-vector compatibility.
