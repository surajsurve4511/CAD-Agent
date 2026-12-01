# Contributing to CAD-Agent

Thank you for contributing to **CAD-Agent**! Our mission is to democratize AI-driven 3D CAD modeling and 2D engineering drawing generation on open-source FreeCAD and CPU-trainable small language models.

## Priority Areas for Contributors
1. **TechDraw Dimensioning (`add_dimension`):** Select projected edges in FreeCAD TechDraw to add automated engineering dimensions.
2. **MCP Server Wrapper:** Expose `tools.py` as a live Model Context Protocol (MCP) server for multi-turn closed-loop CAD generation.
3. **Expanded Part Families:** Add sketch-and-extrude, revolve, loft, and sweep traces to `generate_dataset.py`.
4. **CATIA / OpenCASCADE Backends:** Implement the `tools.py` schema against additional CAD engines.

## Licensing & Commercial Inquiries
CAD-Agent is licensed under **GNU AGPL-3.0-or-later**.
- Derivative works and hosted CAD-generation APIs/SaaS must remain open-source under AGPL-3.0 with attribution to **Suraj Prakash Surve**.
- For **commercial/proprietary licensing** or enterprise CAD automation consulting, contact **Suraj Prakash Surve** (`@surajsurve4511` / [surajsurve4511.github.io](https://surajsurve4511.github.io)).
