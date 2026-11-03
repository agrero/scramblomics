def test_public_package_imports_without_gpu_dependencies():
    import protein_scramble

    assert protein_scramble.SequenceRecord is not None


def test_public_exports_are_stable():
    import protein_scramble

    assert "SequenceRecord" in protein_scramble.__all__
    assert "StructureRecord" in protein_scramble.__all__
