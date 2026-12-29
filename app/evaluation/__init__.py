"""Evaluation: how good finished profiles are, measured against reference facts.

This package is separate from the extraction. It only reads what the extraction has
written, uses none of its rules, and nothing in the extraction imports it. A mistake in
the extraction can therefore not hide itself here.

* ``normalize`` decides when two spellings are the same.
* ``dataset`` holds the gold dataset: the facts that a profile should contain.
* ``predictions`` reads the profiles.
* ``phrases`` finds the claims in a freely written overview.
* ``matching`` compares a profile with the gold facts.
* ``sources`` holds the quotations that were found on the official pages.
* ``evidence`` checks whether a profile can be traced to these pages.
* ``scoring`` turns the result into precision, recall and F1.
* ``confidence`` puts the confidence scores next to the measured quality.
* ``report`` brings everything together, and ``summary`` turns it into text.
* ``capture`` looks quotations up on the websites. Only this part needs a network.

Run it with ``python -m app.evaluate``.
"""
