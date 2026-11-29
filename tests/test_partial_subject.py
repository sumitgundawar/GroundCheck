from app import guards_output as g


def _src(title):
    return {"title": f"{title}: Dosage", "topic": title}


def _flag(query, *titles):
    terms = g._salient_terms(query)
    return g._partial_subjects(terms, terms, [_src(t) for t in titles])


def test_component_of_combination_is_partial():
    assert _flag("What is the dose of emtricitabine?",
                 "Emtricitabine / Tenofovir alafenamide Viatris (emtricitabine;tenofovir alafenamide)") == ["emtricitabine"]


def test_prefix_of_longer_generic_is_partial():
    assert _flag("What does trastuzumab treat?", "Enhertu (trastuzumab deruxtecan)") == ["trastuzumab"]


def test_full_generic_named_is_not_partial():
    assert _flag("What does trastuzumab deruxtecan treat?", "Enhertu (trastuzumab deruxtecan)") == []
    assert _flag("What is the dose of emtricitabine and tenofovir alafenamide?",
                 "Emtricitabine / Tenofovir alafenamide Viatris (emtricitabine;tenofovir alafenamide)") == []


def test_brand_named_is_not_partial():
    assert _flag("What does Enhertu treat?", "Enhertu (trastuzumab deruxtecan)") == []


def test_single_substance_and_plain_titles_are_not_partial():
    assert _flag("What is the dose of lisinopril?", "Zestril (lisinopril)") == []
    assert _flag("What is the dose of lisinopril?", "Lisinopril tablets") == []


def test_a_single_substance_source_among_partials_keeps_answering():
    assert _flag("What does trastuzumab treat?", "Enhertu (trastuzumab deruxtecan)", "Herceptin (trastuzumab)") == []
