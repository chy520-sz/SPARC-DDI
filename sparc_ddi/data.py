"""Drug IDs shared by retrieval and role calibration."""


def drug_ids(rows):
    return set(rows.ID1) | set(rows.ID2)
