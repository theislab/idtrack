note_table(
    [
        ('other_release', 'api.convert("MLL2")', None),
        ('other_release_same_gene', 'api.convert("RACK1", from_release=75)', None),
        ('other_reading', 'api.convert("MCM2")', None),
        ('other_reading_not_followed', 'api.convert("NAA38", budget_states=25)', None),
        ('also_read_same_step', None, ('a string that one step reads as several identifiers at one release (:ref:`reading-rules`)', '<string> is also read as <identifier> (<match>) at the same step and release; its answer, <genes>, is ranked with the reading shown.')),
        ('spreadsheet_date', 'api.convert("1-Mar")', None),
        ('greek_letter', 'api.convert("IL-1β")', None),
        ('answers_differ_in_range', None, ('a reading at a range of releases whose releases answer differently (:py:func:`idtrack.notes.range_note`)', '<identifier> answers differently inside the range read (at <releases> <genes>; ...): the answer is the tie of those genes.')),
    ]
)
