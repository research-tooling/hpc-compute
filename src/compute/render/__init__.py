"""Renderers. The one-way boundary: everything above reads ``model``, nothing below formats.

A renderer may turn a number into text and a ``Severity`` into a color. It may not decide what is
critical, re-probe anything, or invent a value the collector did not put in the snapshot.
"""
