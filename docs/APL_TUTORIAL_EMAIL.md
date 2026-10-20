# Email draft for Jennifer

Recipients must accept the read-access invitations before opening the private
links. The tutorial uses the supported `main` branches of both repositories.

**Subject:** ATOM-Translate / GEOS: step-by-step tutorial for APL review

Hi Jennifer,

I've put together a step-by-step walkthrough for the GEOS agents and their
integration with APL Stateful-Orchestration:

[Manual setup and demo tutorial](https://github.com/NexusATOM/nexus-atom-geos/blob/main/examples/README.md)

Please accept the GitHub invitations first, then follow the clone and setup
commands at the top of the tutorial.

It starts with cloning the two Nexus repositories and installing the complete
development environment, then walks through the standalone agents, inspection
of the recorded GEOS translation, and the offline APL integration. Each step
includes commands, expected results, and the evidence to inspect. These initial
demos require no model calls.

The README also explains the code layout: `geos_agents` contains the specialist
agents and engineering tools; `nexus_atom_geos` connects them to ATOM and contains
the GEOS translation and validation workflows. The shared platform is in
[nexus-atom-translate](https://github.com/NexusATOM/nexus-atom-translate).
APL retains ownership of high-level orchestration.

For a new model-backed Fortran-to-JAX run, the
[operator tutorial](https://github.com/NexusATOM/nexus-atom-geos/blob/main/docs/PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md)
covers the additional pinned environment, study registration, and manual
candidate-review gates. Both workflows support Linux and macOS. The live tutorial documents Linux
dependencies, sandbox preflight, and using your own API key with a selected
provider/model or an OpenAI-compatible endpoint; Codex is optional. The recorded results are component
validation, not full-GEOS qualification, and continual-learning benefits remain
to be evaluated in subsequent runs.

I'd appreciate your review of the delegation interface, completion checks,
and evidence/state records, especially how these should align with APL's
preferred orchestration workflow. The offline demo identifies the exact APL
revision used so we can agree on any updates together.

Best,
Jordan
