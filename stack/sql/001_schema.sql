CREATE TABLE IF NOT EXISTS observations (
    step INTEGER NOT NULL,
    sensor_id INTEGER NOT NULL,
    model_sensor_id INTEGER,
    station_id BIGINT,
    source TEXT NOT NULL DEFAULT 'PEMS04',
    source_file TEXT,
    event_time TEXT NOT NULL,
    flow DOUBLE PRECISION NOT NULL,
    occupancy DOUBLE PRECISION NOT NULL,
    speed DOUBLE PRECISION NOT NULL,
    density DOUBLE PRECISION NOT NULL,
    synthetic BOOLEAN NOT NULL DEFAULT FALSE,
    received_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (step, sensor_id)
);

CREATE TABLE IF NOT EXISTS forecasts (
    origin_step INTEGER NOT NULL,
    target_step INTEGER NOT NULL,
    sensor_id INTEGER NOT NULL,
    model_sensor_id INTEGER,
    station_id BIGINT,
    horizon_min INTEGER NOT NULL,
    predicted_density DOUBLE PRECISION NOT NULL,
    origin_density DOUBLE PRECISION NOT NULL,
    model_name TEXT NOT NULL DEFAULT 'Ridge',
    absolute_error DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (origin_step, sensor_id, horizon_min)
);

ALTER TABLE observations ADD COLUMN IF NOT EXISTS model_sensor_id INTEGER;
ALTER TABLE observations ADD COLUMN IF NOT EXISTS station_id BIGINT;
ALTER TABLE observations ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'PEMS04';
ALTER TABLE observations ADD COLUMN IF NOT EXISTS source_file TEXT;
UPDATE observations SET model_sensor_id=sensor_id WHERE model_sensor_id IS NULL;

ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS model_sensor_id INTEGER;
ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS station_id BIGINT;
ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS model_name TEXT NOT NULL DEFAULT 'Ridge';
UPDATE forecasts SET model_sensor_id=sensor_id WHERE model_sensor_id IS NULL;

CREATE INDEX IF NOT EXISTS forecasts_target_idx ON forecasts(target_step, sensor_id);
CREATE INDEX IF NOT EXISTS forecasts_sensor_origin_idx ON forecasts(sensor_id, origin_step DESC);
CREATE INDEX IF NOT EXISTS observations_sensor_step_idx ON observations(sensor_id, step DESC);
