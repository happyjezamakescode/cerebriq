from cortexlocal_demo.scan_names import ScanLabel, scan_label, session_order


def test_a_lab_name_gives_the_animal_and_the_day() -> None:
    assert scan_label("236_Day7") == ScanLabel("236", "7", "day")
    assert scan_label("237_day1.nii.gz") == ScanLabel("237", "1", "day")
    assert scan_label("236_Day7").text == "Animal 236, day 7"


def test_a_day_with_a_suffix_is_kept_as_written() -> None:
    assert scan_label("236_day1-2") == ScanLabel("236", "1-2", "day")


def test_a_bids_name_gives_the_animal_and_the_session() -> None:
    label = scan_label("sub-M295_ses-01_acq-T2high_T2w.nii.gz")

    assert label == ScanLabel("M295", "01", "session")
    assert label.text == "Animal M295, session 01"


def test_a_name_of_another_kind_is_not_guessed() -> None:
    assert scan_label("phantom (synthetic)") is None
    assert scan_label("brain_final.nii") is None
    assert scan_label("236_dayX") is None


def test_sessions_sort_by_their_number() -> None:
    labels = [scan_label(name) for name in ("236_Day10", "236_day1-2", "236_Day7", "236_day1")]

    assert [label.session for label in sorted(labels, key=session_order)] == ["1", "1-2", "7", "10"]
