UPDATE features SET
  x_macro = (SELECT jsonb_agg(i::real / 240 ORDER BY i) FROM generate_series(0, 239) AS s(i)),
  x_micro = (SELECT jsonb_agg(i::real / 192 ORDER BY i) FROM generate_series(0, 191) AS s(i))
WHERE feature_id = 'demo';
