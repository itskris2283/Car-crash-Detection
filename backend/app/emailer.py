"""
Email notification module for sending accident alerts with attachments.
Supports SMTP with SSL/TLS for secure email delivery.
"""
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from typing import List, Tuple, Dict, Optional
import logging
import os

logger = logging.getLogger(__name__)


def send_alert_email(
    smtp_cfg: Dict[str, str],
    to_addr: str,
    subject: str,
    body: str,
    attachments: Optional[List[Tuple[str, bytes, str]]] = None
) -> bool:
    """
    Send alert email with optional attachments.
    
    Args:
        smtp_cfg: SMTP configuration dict with keys:
                 - host: SMTP server hostname
                 - port: SMTP server port
                 - user: SMTP username
                 - pass: SMTP password
        to_addr: Recipient email address
        subject: Email subject
        body: Email body (plain text or HTML)
        attachments: List of (filename, data, mimetype) tuples
        
    Returns:
        True if email sent successfully, False otherwise
    """
    try:
        logger.info(f"Sending alert email to {to_addr}")
        
        # Create message
        msg = MIMEMultipart()
        msg['From'] = smtp_cfg['user']
        msg['To'] = to_addr
        msg['Subject'] = subject
        
        # Add body
        msg.attach(MIMEText(body, 'plain'))
        
        # Add attachments if provided
        if attachments:
            for filename, data, mimetype in attachments:
                try:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(data)
                    encoders.encode_base64(part)
                    part.add_header(
                        'Content-Disposition',
                        f'attachment; filename= {filename}'
                    )
                    msg.attach(part)
                    logger.debug(f"Attached file: {filename}")
                except Exception as e:
                    logger.error(f"Failed to attach {filename}: {e}")
        
        # Send email
        port = int(smtp_cfg['port'])
        context = ssl.create_default_context()
        
        with smtplib.SMTP_SSL(smtp_cfg['host'], port, context=context) as server:
            server.login(smtp_cfg['user'], smtp_cfg['pass'])
            text = msg.as_string()
            server.sendmail(smtp_cfg['user'], to_addr, text)
        
        logger.info("Alert email sent successfully")
        return True
    
    except Exception as e:
        logger.error(f"Failed to send alert email: {e}")
        return False


def create_accident_alert_body(
    event: Dict,
    job_id: str,
    video_filename: str,
    total_cars: int
) -> str:
    """
    Create formatted email body for accident alert.
    
    Args:
        event: Accident event dictionary
        job_id: Job identifier
        video_filename: Original video filename
        total_cars: Total number of cars detected
        
    Returns:
        Formatted email body
    """
    body = f"""
ACCIDENT ALERT - Automatic Detection System

An accident has been detected in your CCTV footage.

DETAILS:
- Video: {video_filename}
- Job ID: {job_id}
- Detection Time: {event.get('timestamp', 'Unknown')}
- Frame: {event.get('impact_frame', 'Unknown')}
- Involved Vehicles: {len(event.get('involved_tracks', []))} cars
- Confidence: {event.get('confidence', 0):.2f}
- Reason: {event.get('reason', 'Unknown')}

ANALYSIS:
- Total cars detected in video: {total_cars}
- IoU overlap at impact: {event.get('iou', 0):.3f}

Please review the attached images and access the full annotated video through the web interface.

This is an automated alert from the Car Accident Detection System.
"""
    return body.strip()


def send_accident_alert(
    smtp_cfg: Dict[str, str],
    to_addr: str,
    event: Dict,
    job_id: str,
    video_filename: str,
    snapshot_path: Optional[str] = None,
    gif_path: Optional[str] = None,
    total_cars: int = 0
) -> bool:
    """
    Send accident alert email with snapshot and GIF attachments.
    
    Args:
        smtp_cfg: SMTP configuration
        to_addr: Recipient email
        event: Accident event data
        job_id: Job identifier
        video_filename: Original video filename
        snapshot_path: Path to snapshot image
        gif_path: Path to GIF animation
        total_cars: Total cars detected
        
    Returns:
        Success status
    """
    subject = f"🚨 ACCIDENT DETECTED - {video_filename}"
    body = create_accident_alert_body(event, job_id, video_filename, total_cars)
    
    # Prepare attachments
    attachments = []
    
    # Add snapshot if available
    if snapshot_path and os.path.exists(snapshot_path):
        try:
            with open(snapshot_path, 'rb') as f:
                snapshot_data = f.read()
            attachments.append((
                f"accident_snapshot_{job_id}.jpg",
                snapshot_data,
                "image/jpeg"
            ))
        except Exception as e:
            logger.error(f"Failed to read snapshot {snapshot_path}: {e}")
    
    # Add GIF if available
    if gif_path and os.path.exists(gif_path):
        try:
            with open(gif_path, 'rb') as f:
                gif_data = f.read()
            attachments.append((
                f"accident_animation_{job_id}.gif",
                gif_data,
                "image/gif"
            ))
        except Exception as e:
            logger.error(f"Failed to read GIF {gif_path}: {e}")
    
    return send_alert_email(smtp_cfg, to_addr, subject, body, attachments)


def test_smtp_connection(smtp_cfg: Dict[str, str]) -> bool:
    """
    Test SMTP connection configuration.
    
    Args:
        smtp_cfg: SMTP configuration dictionary
        
    Returns:
        True if connection successful, False otherwise
    """
    try:
        logger.info("Testing SMTP connection...")
        
        port = int(smtp_cfg['port'])
        context = ssl.create_default_context()
        
        with smtplib.SMTP_SSL(smtp_cfg['host'], port, context=context) as server:
            server.login(smtp_cfg['user'], smtp_cfg['pass'])
        
        logger.info("SMTP connection test successful")
        return True
    
    except Exception as e:
        logger.error(f"SMTP connection test failed: {e}")
        return False