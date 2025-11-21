"""
Скрипт для очистки дубликатов и низкокачественных записей
Использует улучшенные алгоритмы сравнения
"""

import numpy as np
import logging
from db import get_session, init_db
from models import Face, Visit
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Вычислить косинусное сходство"""
    try:
        vec1 = vec1 / (np.linalg.norm(vec1) + 1e-8)
        vec2 = vec2 / (np.linalg.norm(vec2) + 1e-8)
        return float(np.dot(vec1, vec2))
    except:
        return 0.0


def find_duplicates(threshold=0.30):
    """
    Найти дубликаты с улучшенным алгоритмом
    threshold: порог similarity для объединения (рекомендуется 0.28-0.32)
    """
    db_session = get_session()
   
    try:
        all_faces = db_session.query(Face).filter(
            Face.status != 'employee'
        ).order_by(Face.first_seen).all()
       
        if len(all_faces) < 2:
            logger.info("Not enough faces to check for duplicates")
            return []
       
        logger.info(f"Checking {len(all_faces)} faces for duplicates (threshold={threshold:.3f})...")
       
        embeddings = []
        for face in all_faces:
            emb = np.array(Face.embedding_to_list(face.embedding), dtype=np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            embeddings.append({
                'face_id': face.id,
                'person_id': face.person_id,
                'embedding': emb,
                'first_seen': face.first_seen,
                'detection_count': face.detection_count,
                'total_time': face.total_time_seconds
            })
       
        duplicate_groups = []
        processed = set()
       
        for i in range(len(embeddings)):
            if embeddings[i]['face_id'] in processed:
                continue
           
            group = [embeddings[i]]
            processed.add(embeddings[i]['face_id'])
           
            for j in range(i + 1, len(embeddings)):
                if embeddings[j]['face_id'] in processed:
                    continue
               
                similarities = []
                for member in group:
                    sim = cosine_similarity(embeddings[j]['embedding'], member['embedding'])
                    similarities.append(sim)
               
                max_sim = max(similarities)
                avg_sim = np.mean(similarities)
               
                combined_sim = 0.7 * max_sim + 0.3 * avg_sim
               
                if combined_sim >= threshold:
                    group.append(embeddings[j])
                    processed.add(embeddings[j]['face_id'])
                    logger.info(f"  Found similar: Face #{embeddings[j]['face_id']} ~ #{embeddings[i]['face_id']} (sim: {combined_sim:.3f})")
           
            if len(group) > 1:
                duplicate_groups.append(group)
       
        db_session.close()
        return duplicate_groups
       
    except Exception as e:
        logger.error(f"Error finding duplicates: {e}")
        db_session.close()
        return []


def merge_group(group, dry_run=True):
    """
    Объединить группу дубликатов
    Оставляет запись с наибольшим количеством визитов и временем
    """
    db_session = get_session()
   
    try:
        group_sorted = sorted(
            group,
            key=lambda x: (x['total_time'], x['detection_count'], x['first_seen']),
            reverse=True
        )
       
        primary = group_sorted[0]
        duplicates = group_sorted[1:]
       
        logger.info(f"\n{'='*60}")
        logger.info(f"Merging group of {len(group)} faces:")
        logger.info(f"  PRIMARY: Face #{primary['face_id']}, Person #{primary['person_id']}")
        logger.info(f"           Time: {primary['total_time']:.1f}s, Detections: {primary['detection_count']}")
       
        if dry_run:
            logger.info(f"  [DRY RUN] Would delete:")
            total_lost_time = 0
            total_lost_detections = 0
            for dup in duplicates:
                logger.info(f"    - Face #{dup['face_id']}, Person #{dup['person_id']}")
                logger.info(f"      Time: {dup['total_time']:.1f}s, Detections: {dup['detection_count']}")
                total_lost_time += dup['total_time']
                total_lost_detections += dup['detection_count']
            
            logger.info(f"  [DRY RUN] Would merge into primary:")
            logger.info(f"    + Time: {total_lost_time:.1f}s")
            logger.info(f"    + Detections: {total_lost_detections}")
            return
       
        primary_face = db_session.query(Face).filter(Face.id == primary['face_id']).first()
        
        if not primary_face:
            logger.error(f"Primary face #{primary['face_id']} not found!")
            return
        
        for dup in duplicates:
            dup_face = db_session.query(Face).filter(Face.id == dup['face_id']).first()
            if not dup_face:
                continue
            
            visits = db_session.query(Visit).filter(Visit.face_id == dup['face_id']).all()
            for visit in visits:
                visit.face_id = primary['face_id']
            
            primary_face.total_time_seconds += dup_face.total_time_seconds
            primary_face.detection_count += dup_face.detection_count
            
            logger.info(f"  Deleting Face #{dup['face_id']}, Person #{dup['person_id']}")
            logger.info(f"    Transferred {len(visits)} visits")
            db_session.delete(dup_face)
       
        db_session.commit()
        logger.info(f"✓ Group merged successfully")
        logger.info(f"✓ New stats for #{primary_face.id}: {primary_face.total_time_seconds:.1f}s, {primary_face.detection_count} detections")
       
    except Exception as e:
        logger.error(f"Error merging group: {e}")
        db_session.rollback()
    finally:
        db_session.close()


def delete_low_quality_faces(min_time=5.0, min_detections=3, dry_run=True):
    """
    Удалить низкокачественные записи (слишком короткие визиты)
    min_time: минимальное время в секундах
    min_detections: минимальное количество детекций
    """
    db_session = get_session()
    
    try:
        low_quality = db_session.query(Face).filter(
            Face.status != 'employee',
            Face.total_time_seconds < min_time,
            Face.detection_count < min_detections
        ).all()
        
        if not low_quality:
            logger.info("No low-quality faces found")
            return
        
        logger.info(f"\nFound {len(low_quality)} low-quality faces:")
        
        for face in low_quality:
            logger.info(f"  Face #{face.id}: {face.total_time_seconds:.1f}s, {face.detection_count} detections")
        
        if dry_run:
            logger.info(f"\n[DRY RUN] Would delete {len(low_quality)} faces")
            return
        
        response = input(f"\nDelete these {len(low_quality)} low-quality faces? (yes/no): ")
        if response.lower() != 'yes':
            logger.info("Deletion cancelled")
            return
        
        for face in low_quality:
            db_session.delete(face)
        
        db_session.commit()
        logger.info(f"✓ Deleted {len(low_quality)} low-quality faces")
        
    except Exception as e:
        logger.error(f"Error deleting low-quality faces: {e}")
        db_session.rollback()
    finally:
        db_session.close()


def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║              Advanced Duplicate Cleanup Tool                 ║
    ║    Улучшенные алгоритмы поиска и объединения дубликатов      ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
   
    init_db()
   
    logger.info("\n[Step 1] Scanning for duplicates...")
    print("\nВыберите порог объединения (similarity threshold):")
    print("  0.28 - Строгий (меньше объединений, надежнее)")
    print("  0.30 - Средний (рекомендуется)")
    print("  0.32 - Мягкий (больше объединений, но могут быть ошибки)")
    
    threshold_input = input("\nВведите порог (0.28-0.35) [default: 0.30]: ").strip()
    threshold = float(threshold_input) if threshold_input else 0.30
    
    duplicate_groups = find_duplicates(threshold=threshold)
   
    if not duplicate_groups:
        logger.info("✓ No duplicates found!")
    else:
        logger.info(f"\n[Step 2] Found {len(duplicate_groups)} groups of duplicates")
        
        total_duplicates = sum(len(group) - 1 for group in duplicate_groups)
        logger.info(f"Total duplicate faces to merge: {total_duplicates}")
        
        print("\n" + "="*60)
        print("PREVIEW OF MERGES (DRY RUN):")
        print("="*60)
        for group in duplicate_groups:
            merge_group(group, dry_run=True)
        
        print("\n" + "="*60)
        response = input("\nProceed with merging? This will DELETE duplicate records! (yes/no): ")
        
        if response.lower() != 'yes':
            logger.info("Merge cancelled by user")
        else:
            logger.info("\n[Step 3] Merging duplicates...")
            for i, group in enumerate(duplicate_groups, 1):
                logger.info(f"\nProcessing group {i}/{len(duplicate_groups)}...")
                merge_group(group, dry_run=False)
            
            logger.info("\n✓ All duplicates merged successfully!")
            logger.info(f"✓ Merged {total_duplicates} duplicate records")
            
            try:
                with open("RELOAD_EMBEDDINGS.flag", "w") as f:
                    f.write("1")
                logger.info("✓ Reload flag created for main process")
            except Exception as e:
                logger.warning(f"Could not create reload flag: {e}")
    
    print("\n" + "="*60)
    print("STEP 4: LOW-QUALITY FACE CLEANUP")
    print("="*60)
    print("\nУдалить записи с малым временем/количеством детекций?")
    print("Это поможет убрать случайные ложные срабатывания.")
    
    response = input("\nПроверить низкокачественные записи? (yes/no): ")
    
    if response.lower() == 'yes':
        min_time = float(input("Минимальное время (секунды) [default: 5]: ").strip() or "5")
        min_detections = int(input("Минимальное количество детекций [default: 3]: ").strip() or "3")
        
        delete_low_quality_faces(min_time=min_time, min_detections=min_detections, dry_run=False)
    
    logger.info("\n✓ Cleanup complete!")
    logger.info("\nРекомендации:")
    logger.info("1. Перезапустите систему распознавания для применения изменений")
    logger.info("2. Проверьте админ-панель для контроля результатов")
    logger.info("3. При необходимости отрегулируйте пороги в .env файле")


if __name__ == "__main__":
    main()