// MongoDB initialization script
db = db.getSiblingDB('cctv_detector');

// Create collections with indexes
db.createCollection('jobs');
db.jobs.createIndex({ "job_id": 1 }, { unique: true });
db.jobs.createIndex({ "created_at": -1 });
db.jobs.createIndex({ "status": 1 });

db.createCollection('events');
db.events.createIndex({ "job_id": 1 });
db.events.createIndex({ "timestamp": 1 });
db.events.createIndex({ "job_id": 1, "timestamp": 1 });

print('Database initialized successfully!');