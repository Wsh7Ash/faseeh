# Faseeh Governance Model

## Overview

Faseeh follows an open governance model designed to ensure transparency, community participation, and long-term sustainability of the Arabic LLM family. This document outlines how decisions are made, roles and responsibilities, and processes for contributing to the project.

## Core Principles

1. **Transparency**: All decisions, discussions, and voting records are public
2. **Meritocracy**: Influence is earned through contribution and expertise
3. **Inclusivity**: Special effort to include underrepresented Arabic dialects and regions
4. **Sustainability**: Designed for long-term maintenance beyond initial funding
5. **Scientific Rigor**: Decisions based on evidence, benchmarks, and peer review

## Roles & Responsibilities

### 1. Core Contributors
Anyone who has made significant contributions to the project (code, data, documentation, research).

**Responsibilities**:
- Review and merge pull requests
- Participate in technical discussions
- Mentor new contributors
- Represent Faseeh at conferences and events

**Recognition**: Listed in CONTRIBUTORS.md with contribution badges

### 2. Maintainers
Elected core contributors with additional responsibilities.

**Responsibilities**:
- Set technical direction and roadmap
- Manage release process
- Handle security issues and emergency patches
- Oversee working groups
- Maintain relationships with compute/data partners

**Election**: Annual election by core contributors (single transferable vote)

### 3. Technical Steering Committee (TSC)
5-7 members responsible for high-level technical decisions.

**Responsibilities**:
- Approve major architectural changes
- Resolve disputes between working groups
- Set standards for model releases and evaluations
- Approve RFCs that affect core components
- Manage project risk and sustainability

**Composition**:
- 3 elected by core contributors
- 2 appointed by compute partners (SDAIA, QCRI, TII, MBZUAI)
- 1 appointed by academic consortium

**Term**: 2 years, staggered elections

### 4. Working Group Leads
Leaders of each functional area who report to the TSC.

**Working Groups**:
- Corpus Working Group (data collection, cleaning, dialect tagging)
- Tokenizer Working Group (morphology-aware tokenization)
- Base Model Working Group (architecture, pre-training)
- Chat/RLHF Working Group (instruction tuning, cultural alignment)
- Evaluation Working Group (benchmarks, cultural tests)
- Infrastructure Working Group (distributed training, carbon tracking)
- API/Serving Working Group (deployment, inference optimization)
- Documentation & Outreach Working Group

**Responsibilities**:
- Set working group goals and milestones
- Coordinate contributions within the group
- Report progress to TSC
- Mentor new contributors in the group

### 5. Community Advisory Board
External experts providing guidance on ethical, social, and cultural aspects.

**Composition**:
- Arabic linguists and dialectologists
- Ethicists and social scientists
- Representatives from civil society organizations
- Journalists and media experts
- Educators and language policy experts

**Responsibilities**:
- Review training data for bias and representation
- Advise on cultural alignment in RLHF
- Provide guidance on sensitive topics
- Review model outputs for societal impact

## Decision Making Process

### Routine Decisions
Made by maintainers or working group leads through consensus in public forums (GitHub issues, Discord, mailing lists).

### Significant Technical Changes
Require an RFC (Request for Comments) process:
1. **Proposal**: Submit RFC to `/rfcs` directory
2. **Discussion**: 14-day public comment period
3. **Revision**: Incorporate feedback
4. **Vote**: TSC votes (simple majority required)
5. **Implementation**: Merge after approval

### Major Releases
- **Minor releases** (e.g., v0.2.0): Maintainer approval
- **Major releases** (e.g., v1.0.0): TSC approval
- **Emergency patches**: Maintainer approval with post-facto TSC notification

### Budget & Resource Allocation
Managed by the TSC with input from working group leads on technical needs.

## Conflict Resolution

1. **Initial Attempt**: Direct discussion between parties
2. **Mediation**: Involve working group lead or maintainer
3. **Escalation**: TSC review and binding decision
4. **Appeal**: Community Advisory Board review (for ethical/cultural issues)

## Communication Channels

- **GitHub Issues**: Bug reports, feature requests, RFCs
- **GitHub Discussions**: General questions, project direction
- **Discord**: Real-time chat (channels: #general, #dev, #research, #data, #working-groups)
- **Mailing List**: Low-volume announcements (faseeh-announce@googlegroups.com)
- **Monthly Community Call**: Open video call for all contributors
- **Working Group Meetings**: Regular syncs (published in advance)

## Release Process

### Versioning
We use [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking changes to API or model interface
- **MINOR**: New capabilities, backwards compatible
- **PATCH**: Bug fixes, minor improvements

### Pre-release Checklist
- [ ] All tests pass (CI)
- [ ] Documentation updated
- [ ] Security audit completed
- [ ] Evaluation benchmarks run
- [ ] Carbon footprint reported
- [ ] TSC approval (for major/minor)
- [ ] Release notes drafted
- [ ] Contributors acknowledged

### Post-release Activities
- [ ] Tag pushed to GitHub
- [ ] Model uploaded to Hugging Face Hub
- [ ] Announcement sent to mailing list
- [ ] Blog post published
- [ ] Social media announcement
- [ ] Update deployment documentation

## Financial Transparency

All funding sources and expenditures are publicly documented in `/financial`:
- Grant awards (with amounts and duration)
- Compute donations (valued at market rates)
- Expenses (data licensing, annotation, travel, etc.)
- Annual financial report audited by third party

## Diversity & Inclusion

### Linguistic Diversity
Special efforts to include:
- Underrepresented dialects (Sudanese, Yemeni, Mauritanian)
- Code-switching patterns (Arabizi, French-Arabic, English-Arabic)
- Historical Arabic texts (pre-modern, classical)
- Minority language influences (Nubi, Domari, Berber loans)

### Geographic Representation
Working groups aim for balanced representation from:
- Gulf Cooperation Council (KSA, UAE, Kuwait, Qatar, Bahrain, Oman)
- Levant (Jordan, Lebanon, Syria, Palestine)
- North Africa (Morocco, Algeria, Tunisia, Libya, Mauritania)
- Nile Valley (Egypt, Sudan)
- Arab Diaspora (Europe, Americas, Southeast Asia)

### Gender Equity
Minimum 40% representation of women and gender minorities in:
- Working group leadership
- Speaking invitations at events
- Author lists on papers
- Code review panels

## Amendment Process

This governance document can be amended by:
1. Proposal in `/rfcs` directory
2. 30-day public comment period
3. Approval by 2/3 vote of Technical Steering Committee
4. Ratification by majority of core contributors

## Dissolution

In the unlikely event that Faseeh must be dissolved:
1. All code, data, and models released under current licenses
2. Remaining funds donated to Arabic language preservation organizations
3. Archive preserved at Internet Archive and academic institutions
4. Community given 60-day notice to fork or migrate work
