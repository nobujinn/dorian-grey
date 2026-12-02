from dorian_gray.data.casia2 import group


def test_group_by_type_and_format():
    assert group("Tp_D_CND_M_N_ani00018_sec00096_00138.tif") == "spliced_tif"
    assert group("Tp_S_NNN_S_N_arc00001_arc00001_00001.jpg") == "copymove_jpg"
    assert group("Tp_D_NNN_S_N_arc00001_ani00001_00001.bmp") is None
