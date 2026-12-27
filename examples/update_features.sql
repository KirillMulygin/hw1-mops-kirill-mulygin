UPDATE features SET
  x_macro = to_jsonb(array_fill(1::real, ARRAY[240])),
  x_micro = to_jsonb(array_fill(1::real, ARRAY[192]))
WHERE feature_id = 'demo';
