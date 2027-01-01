# Tests

This directory contains the `pyseldonlib` bindings and package tests.

These tests mirror the suite in the main Seldon repository, running against the Python package.

The `seldoncore` directory tests the bindings to the Seldon C++ library, and `allother` tests the Python package itself.

The `activity_driven` test for a 10-agent meanfield fails upstream in Seldon and is disabled in this suite.