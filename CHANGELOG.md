# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2](https://github.com/sunsided/planning-qubo/compare/v0.2.1...v0.2.2) - 2026-12-29

### Changed

- Link the crate to its page on the planning and search site

## [0.2.1](https://github.com/sunsided/planning-qubo/compare/v0.2.0...v0.2.1) - 2026-11-27

### Added

- Add the pipeline diagram to the README and the crate docs
- Add examples on realistic instances
- Add property tests for SAPI export, base64 and the samplers
- Add D-Wave SAPI export and sample-set parsing
- Add the routing (tour) encoder and decoder
- Add the time-expanded MAPF encoder and decoder
- Add the time-indexed scheduling encoder and decoder
- Add the CSP encoder and decoder
- Add penalty weights chosen from the model
- Add the parallel feature with sample_parallel and resume_parallel
- Add tabu search and parallel tempering samplers

### Changed

- Update the README audience to the current crate
- Bound the bakery brute force by the horizon as the encoder does
- Report each violated constraint name once
- Test parsing an answer to the scaled Ising export
- Spell out QUBO and QAOA on first use in the README

### Fixed

- Fix variable collisions in the CSP and MAPF encoders

## [0.2.0](https://github.com/sunsided/planning-qubo/compare/v0.1.0...v0.2.0) - 2026-11-23

### Changed

- Use the Status and Unlimited types from search-core 0.3.2 ([#5](https://github.com/sunsided/planning-qubo/pull/5))
- Use the Status and Unlimited types from search-core 0.3.2

## [0.1.0](https://github.com/sunsided/planning-qubo/releases/tag/v0.1.0) - 2026-11-23

### Added

- Add a "Who this is for" section to the README
- Add reusable workspaces, budgets and resume to the samplers
- Add QUBO and Ising models, penalty builder and samplers
- Add dormant release automation with release-plz
- Add CONTRIBUTING.md
- Add git hooks and Copilot review instructions
- Add README badges, a usage example and package excludes
- Add REUSE licensing metadata
- Add supply-chain checks
- Add Codecov configuration
- Add Taskfile and CI workflows

### Changed

- Report the variable limit in SampleError::TooManyVariables
- Set the version to 0.1.0
- Document the overflow bound of the conversion test generator
- Document the alloc and dependency rules for the new modules
- Test the Sampler trait through minimal samplers
- Tighten lints and forbid unsafe code
- Render mermaid diagrams on docs.rs and doctest the README
- Reserve the crate name with a 0.0.0 placeholder
