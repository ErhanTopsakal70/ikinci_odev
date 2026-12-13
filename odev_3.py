#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 19:55:18 2026

@author: erhan
"""


import cv2
import numpy as np

kamera = cv2.VideoCapture(0)#kamerayı açmaya yarar

def renk_maskesi(hsv):

    lower_mavi = np.array([100, 100, 100])
    upper_mavi = np.array([130, 255, 255])
    #mavinin başlangıç ve bitiş arasını mavi_maskeye atadık


    lower_kırmızı1 = np.array([0, 100, 100])
    lower_kırmızı2 = np.array([170, 100, 100])
    upper_kırmızı1 = np.array([10, 255, 255])
    upper_kırmızı2 = np.array([179, 255, 255])
    #kırmıznın başlangıç ve bitişleri

    mavi_maske = cv2.inRange(hsv, lower_mavi, upper_mavi)

    kırmızı1 = cv2.inRange(hsv, lower_kırmızı1, upper_kırmızı1)
    kırmızı2 = cv2.inRange(hsv, lower_kırmızı2, upper_kırmızı2)


    kırmızı_maske = cv2.bitwise_or(kırmızı1, kırmızı2)

    return mavi_maske, kırmızı_maske



while True:

    ret, frame = kamera.read()#kameradan görüntü okur ret değişkeni görüntünün alınıp alınamadığını
    #belirtir frame ise her bir karedir

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)#BGR olarak okuduğumuz görüntüyü HSR formatına çevirir

    mavi_maske , kırmızı_maske = renk_maskesi(hsv)

    cnts_mavi , _ = cv2.findContours(mavi_maske, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    #mavilerin konturları
    
    min_area = 500
    
    blue_objects = []
    
    for i in cnts_mavi:
        if cv2.contourArea(i) > min_area:
            blue_objects.append(i)
    #bütün contourları teker teker dolaşır eğerki değer sınır değerden büyükse listeye ekler
    
    contour_pencere = frame.copy()
    #imshow frame girdisi ister o yüzden bunu yazdık
    
    for i in blue_objects:

        cv2.drawContours(contour_pencere, [i], -1, (0, 255, 0), 2)

        M = cv2.moments(i)
        #moment bir sözlük döndürür

        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(contour_pencere, (cx, cy), 5, (0, 0, 255), -1)
            #her mavi nesnenin merkezine 5 piksel yarıçapında kırmızı nokta çizer
    
    if cv2.countNonZero(kırmızı_maske) > 0:
        print("Tehdit Algılandı")

    elif len(blue_objects) == 0:
        print("Nesne Bulunamadı")
    
    
    cv2.imshow("mavi_pencere", mavi_maske)
    cv2.imshow("kırmızı_pencere", kırmızı_maske)
    cv2.imshow("contour_pencere", contour_pencere)
    #3 farklı pencere açıyoruz

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()#kamerayı bırakır
cv2.destroyAllWindows()#açık olan bütün pencereleri kapar
