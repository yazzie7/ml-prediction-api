import ml_api


def test_package_imports_and_has_version():
    assert ml_api.__version__ == "0.1.0"
