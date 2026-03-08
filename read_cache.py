import sqlite3

conn = sqlite3.connect('.mutmut-cache')
cur = conn.cursor()

# Status counts
cur.execute('SELECT status, count(*) FROM mutant GROUP BY status')
print('Status counts:')
for row in cur.fetchall():
    print(f'  {row[0]}: {row[1]}')

# Schema
cur.execute("PRAGMA table_info(Mutant)")
print(f'\nMutant columns: {[r[1] for r in cur.fetchall()]}')

cur.execute("PRAGMA table_info(Line)")
print(f'Line columns: {[r[1] for r in cur.fetchall()]}')

# All mutants with line info
cur.execute('''
    SELECT m.id, m.status, l.line_number, l.line
    FROM mutant m
    JOIN line l ON m.line = l.id
    ORDER BY m.id
''')
print('\nAll mutants:')
for row in cur.fetchall():
    st = 'KILLED' if row[1] == 'ok_killed' else ('SURVIVED' if row[1] == 'bad_survived' else row[1])
    print(f'  #{row[0]:2d}  {st:10s}  L{row[2]:3d}  {row[3].strip()[:80]}')

conn.close()
