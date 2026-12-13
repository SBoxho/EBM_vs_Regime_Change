"""Baseline arms (PLAN §10, §11.2 arms C and D): linear / ridge / HAR and XGBoost + interventional TreeSHAP.

Outside ``runner.jobs.FIT_CODE_FILES``: own job function, own code hash (:func:`common.code_hash`) and
own cache root (``data/cache/fits_baseline``), so nothing here touches the EBM or perm caches.
"""
